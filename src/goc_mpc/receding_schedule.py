"""RecedingScheduleMPC: the agents' motions planned and scheduled over a
receding window of the waypoint solution, a GraphTimingMPC-compatible
(duck-typed) timing layer for `GraphOfConstraintsMPC`.

Each agent's remaining nodes, in the order the waypoint layer routes them
(`GraphOfConstraints.get_agent_paths`), are its motions: a path from its
previous node (or its current state) to the node's configuration. They are
committed one at a time by the prioritized schedule (`goc_mpc.prioritized`,
whose C++ `prioritized_schedule.hpp` has the algorithm), in the waypoint
layer's arrival order. The schedule is kept: cycles whose plan stands
continue it (`advance`), and a solve schedules anew from the current state,
at rest.

The window: a solve plans paths for, and schedules, only a prefix of the
motions in arrival order: those up to the `window`-th motion (or arriving
within `horizon` s of the first), every motion tied with the last one
included. Each agent's share is a prefix of its route. When no motion in the
window can be committed (one waits for a motion outside it), the window
grows and the schedule continues with the motions it adds. Motions outside
the window are tried only after every motion in it has failed, as they would
be in one schedule over all of them, so the window commits the same motions
at the same times as the full schedule. While the plan stands, the window is
extended (`advance`) once an agent with motions left outside it has less than
`lead_time` s of scheduled motion ahead; the new motions continue the
committed schedule. `window=None` and `horizon=None`: every remaining
motion, in one schedule.

Paths come from each agent's segment planner (`plan_batch([(start, goal),
...]) -> paths`, `last_failed`; and `plan_batch(..., parked=)`,
`motions_valid(Q, parked=)` for planning among parked agents), every path of
a call in one batch per agent. With `path_reuse_tolerance`, paths are cached
per (agent, goal node) and reused (as `TracedTimingMPC` does): a path between
two nodes when both endpoints are where they were (within
`path_endpoint_tolerance`), and an agent's first path, from its current
state, when that state lies within `path_reuse_tolerance` of the cached path
to the same goal. With `cache_failures`, a path the planner didn't find is
remembered too, and not planned again while its endpoints stay put.

The schedule's knots are stored in a `GraphTimingMPC` (`set_dense_solution`),
which turns them into the controller's splines (`fill_cubic_splines`) and
answers its queries.

An agent with a park pose (`set_agent_park`) ends its motions there
(`get_agent_paths`' `include_park`): one more motion, to its park entry (no
graph node, so no ordering, dwell or completion), committed just after its
last node's, or for an idle agent with the first motion; none when the
agent is already within `park_tolerance` of it (largest joint difference).
It is committed like any other, so the agents' motions are checked against
it, and a motion whose goal the idle agent stands on is committed once it
has left.
"""

from __future__ import annotations

import numpy as np

from .goc_mpc import GraphTimingMPC
from .prioritized import Schedule, park_arrivals, path_goals, prioritize, velocity_at
from .traced_timing_mpc import _edge_length, _interpolate_trailing, _remainder_from, _torus_columns



class RecedingScheduleMPC:
    def __init__(
            self,
            graph,
            splines,
            segment_planners,
            collision_checker,
            *,
            # The window: the first `window` motions in arrival order, or those
            # arriving within `horizon` s of the first; both None: all of them.
            window: int | None = None,
            horizon: float | None = None,
            # Extend the window once an agent with motions outside it has less
            # than this (s) of scheduled motion ahead.
            lead_time: float = 2.0,
            path_reuse_tolerance: float | None = None,
            path_endpoint_tolerance: float = 1e-4,
            cache_failures: bool = False,
            # An idle agent farther than this (largest joint difference) from
            # its park pose retreats to it.
            park_tolerance: float = 1e-2,
            # The prioritized schedule's options (`goc_mpc.prioritized.prioritize`).
            vmax: float = 1.0,
            clear_margin: float = 0.01,
            check_dt: float = 0.02,
            min_dt: float = 0.02,
            min_hold: float = 0.0,
            sync_window: float = 1.0,
    ):
        if window is not None and horizon is not None:
            raise ValueError("set window or horizon, not both")
        if window is not None and window < 1:
            raise ValueError(f"window must be >= 1 or None, got {window}")
        if horizon is not None and not horizon > 0.0:
            raise ValueError(f"horizon must be > 0 or None, got {horizon}")
        if len(segment_planners) != graph.num_agents or any(p is None for p in segment_planners):
            raise ValueError("RecedingScheduleMPC needs a segment planner for every agent")
        if collision_checker is None:
            raise ValueError("RecedingScheduleMPC needs a collision_checker")
        self.graph = graph
        self.segment_planners = list(segment_planners)
        self.collision_checker = collision_checker
        self.window, self.horizon, self.lead_time = window, horizon, lead_time
        self.path_reuse_tolerance = path_reuse_tolerance
        self.path_endpoint_tolerance = path_endpoint_tolerance
        self.cache_failures = cache_failures
        self.park_tolerance = park_tolerance
        self.options = dict(vmax=vmax, clear_margin=clear_margin, check_dt=check_dt, min_dt=min_dt,
                            min_hold=min_hold, sync_window=sync_window)
        self._torus = [_torus_columns(spec) for spec in graph._robot_specs]
        # The output container: GraphTimingMPC's default costs (none is optimized).
        self._timing = GraphTimingMPC(graph, list(splines), 1.0, 0.0, 1.0, 0.0, 0.0, -1.0, -1.0, -1.0)
        # (agent, goal node) -> (start node or None, start row, goal row, path or None: not found).
        self._path_cache = {}

        #: The kept schedule (`goc_mpc.prioritized.Schedule`: every motion
        #: committed since the last solve), and how far into it the solution is (s).
        self.last_schedule = None
        self._elapsed = 0.0
        self._v_now = None
        #: The controller's clock (`set_time`), the last solve's time on it,
        #: and each node's arrival in the schedules so far, on that clock.
        self._now = 0.0
        self._solve_time = 0.0
        self._arrivals = {}
        self._completed = {}
        # The last solve's problem: per agent its nodes, its goal rows and
        # its start row (state at the solve); per agent how many of its nodes
        # are in the window and how many are committed; the schedule's state.
        self._problem = None
        self._in_window = []
        self._committed = []
        self._state = None
        #: Why the last `advance` re-solved instead (None: it didn't).
        self.last_advance_failure = None
        #: Paths the last solve or extension planned and reused, and the
        #: (agent, goal node) of those the planner didn't find.
        self.last_planned_segments = 0
        self.last_reused_segments = 0
        self.last_failed_segments = 0
        self.last_failed_arcs = []
        #: Per path of the last solve or extension: agent, goal node, its
        #: source ("planned", "reused" or "failed") and the path.
        self.last_traced = []
        #: Window extensions so far, and the motions scheduled now.
        self.extensions = 0

    # ------------------------------------------------------------------ paths

    def _cached(self, agent, start_node, goal_node, start, goal):
        """The cached entry for this path if it still applies: (path,) with
        path None for a remembered failure; else None."""
        entry = self._path_cache.get((agent, goal_node))
        if entry is None:
            return None
        cached_start_node, cached_start, cached_goal, path = entry
        if path is None and not self.cache_failures:
            return None
        if path is not None and self.path_reuse_tolerance is None:
            return None
        spec = self.graph._robot_specs[agent]
        if _edge_length(cached_goal, goal, spec) > self.path_endpoint_tolerance:
            return None
        if start_node is not None or path is None:
            if (cached_start_node != start_node
                    or _edge_length(cached_start, start, spec) > self.path_endpoint_tolerance):
                return None
            return (path,)
        distance, rest = _remainder_from(path, start, self._torus[agent])
        return (rest,) if distance <= self.path_reuse_tolerance else None

    def _paths(self, motions):
        """Per `(agent, k)` of `motions` (agent's k-th remaining node) its
        free path, or None when the planner found none: from the cache, else
        planned, each agent's in one batch."""
        nodes, goals, x0s = self._problem["nodes"], self._problem["goals"], self._problem["x0s"]
        out, to_plan = {}, {}
        for a, k in motions:
            start = x0s[a] if k == 0 else goals[a][k - 1]
            start_node = None if k == 0 else nodes[a][k - 1]
            hit = self._cached(a, start_node, nodes[a][k], start, goals[a][k])
            if hit is not None:
                out[(a, k)] = hit[0]
                self.last_reused_segments += 1
                self.last_traced.append(dict(agent=a, goal_node=nodes[a][k], source="reused",
                                             path=hit[0]))
            else:
                to_plan.setdefault(a, []).append(k)
        for a, ks in to_plan.items():
            planner = self.segment_planners[a]
            pairs = [(x0s[a] if k == 0 else goals[a][k - 1], goals[a][k]) for k in ks]
            leads = planner.plan_batch(pairs)
            failed = list(getattr(planner, "last_failed", None) or [False] * len(ks))
            self.last_planned_segments += len(ks)
            for k, (start, goal), lead, bad in zip(ks, pairs, leads, failed):
                start_node = None if k == 0 else nodes[a][k - 1]
                if bad:
                    out[(a, k)] = None
                    self.last_failed_segments += 1
                    self.last_failed_arcs.append((a, nodes[a][k]))
                    self.last_traced.append(dict(agent=a, goal_node=nodes[a][k], source="failed", path=None))
                    if self.cache_failures:
                        self._path_cache[(a, nodes[a][k])] = (start_node, start.copy(), goal.copy(), None)
                    continue
                lead = np.array(lead, dtype=float)
                dim = lead.shape[1]
                lead[0], lead[-1] = start[:dim], goal[:dim]
                path = _interpolate_trailing(lead, start, goal, self._torus[a])
                out[(a, k)] = path
                self.last_traced.append(dict(agent=a, goal_node=nodes[a][k], source="planned", path=path))
                if self.path_reuse_tolerance is not None:
                    self._path_cache[(a, nodes[a][k])] = (start_node, start.copy(), goal.copy(), path)
        return out

    def clear_path_cache(self):
        self._path_cache.clear()

    def seed_path_cache(self, traced):
        """Fills the path cache from `traced` (a solve's `last_traced`, in
        order): a later solve between the same endpoints reuses these paths."""
        previous = {}
        for t in traced:
            if t["path"] is None:
                continue
            path = np.asarray(t["path"], dtype=float)
            agent, goal = int(t["agent"]), int(t["goal_node"])
            self._path_cache[(agent, goal)] = (previous.get(agent), path[0].copy(), path[-1].copy(), path)
            previous[agent] = goal

    # ----------------------------------------------------------------- window

    def _cut(self, start):
        """The arrival cut of a window starting after `start` motions per
        agent: motions arriving at most at the cut join it. inf: all."""
        arrival = self._problem["arrival"]
        ahead = sorted(arrival[v] for a, nodes in enumerate(self._problem["nodes"]) for v in nodes[start[a]:])
        if not ahead or (self.window is None and self.horizon is None):
            return np.inf
        if self.window is not None:
            return ahead[min(self.window, len(ahead)) - 1]
        return ahead[0] + self.horizon

    def _grow(self):
        """Adds the next window's motions (after those in it now); False if
        every motion is in it already."""
        cut = self._cut(self._in_window)
        nodes, arrival = self._problem["nodes"], self._problem["arrival"]
        grown = False
        for a, ns in enumerate(nodes):
            n = self._in_window[a]
            while n < len(ns) and arrival[ns[n]] <= cut:
                n += 1
            grown = grown or n > self._in_window[a]
            self._in_window[a] = n
        return grown

    # --------------------------------------------------------------- schedule

    def _schedule_window(self):
        """Schedules the window's uncommitted motions after the committed
        ones, growing the window while no motion in it can be committed.
        Returns the motions committed, and why the schedule is blocked (None
        when every motion in the window was committed)."""
        p = self._problem
        nodes = p["nodes"]
        committed_now = []
        while True:
            lists = [list(range(self._committed[a], self._in_window[a])) for a in range(len(nodes))]
            paths = self._paths([(a, k) for a, ks in enumerate(lists) for k in ks])
            unscheduled = {v for a, ns in enumerate(nodes) for v in ns[self._in_window[a]:]}
            schedule = prioritize(
                p["x0s"], [[nodes[a][k] for k in ks] for a, ks in enumerate(lists)],
                [[p["goals"][a][k] for k in ks] for a, ks in enumerate(lists)],
                [[paths[(a, k)] for k in ks] for a, ks in enumerate(lists)],
                self.segment_planners, graph=self.graph, checker=self.collision_checker,
                arrival=p["arrival"], into=p["into"], dwell=p["dwell"], together=p["together"], done=p["done"],
                unscheduled=unscheduled, prior=self._state, **self.options)
            self._state = schedule.state
            self._knots = schedule.knots
            for a, _v, _s, _e, _kind in schedule.motions:
                self._committed[a] += 1
            committed_now += schedule.motions
            if schedule.blocked is None:
                return committed_now, None
            if not self._grow():
                return committed_now, schedule.blocked

    def _commit(self, motions, blocked):
        previous = self.last_schedule.motions if self.last_schedule is not None else []
        self.last_schedule = Schedule(self._knots, list(previous) + list(motions), blocked, self._state)
        if blocked is None:
            self._arrivals.update({v: self._solve_time + end for _a, v, _start, end, _kind in motions})

    def solve(self, x0, v0, remaining_vertices, waypoints, var_assignments, t_by_node=None):
        """Schedules the window of the remaining motions from `x0` at rest
        (see the module docstring). False when no motion can be committed."""
        graph = self.graph
        t_by_node = np.array([]) if t_by_node is None else np.asarray(t_by_node, dtype=float)
        self.last_planned_segments = self.last_reused_segments = self.last_failed_segments = 0
        self.last_failed_arcs = []
        self.last_traced = []
        _parents, agent_nodes, agent_interactions = graph.get_agent_paths(remaining_vertices, var_assignments,
                                                                          t_by_node, include_park=True)
        offsets = graph.agent_col_offsets
        nodes = [[int(v) for v in ns] for ns in agent_nodes]
        x0s = [np.asarray(x0[offsets[i]:offsets[i + 1]], dtype=float) for i in range(graph.num_agents)]
        goals = path_goals(graph, waypoints, nodes, x0s, self.park_tolerance)
        self._problem = dict(nodes=nodes, x0s=x0s, goals=goals,
                             **self._orderings(nodes, list(agent_interactions), t_by_node))
        self._problem["arrival"].update(park_arrivals(nodes, self._problem["arrival"]))
        self._solve_time = self._now
        self._elapsed = 0.0
        self._var_assignments = var_assignments
        self._state = None
        self.last_schedule = None
        self._committed = [0] * graph.num_agents
        self._in_window = [0] * graph.num_agents
        self._grow()
        motions, blocked = self._schedule_window()
        self._commit(motions, blocked)
        if blocked is not None:
            print(f"RecedingScheduleMPC: no prioritized schedule: {blocked}")
            return False
        self._store_schedule()
        return True

    def _orderings(self, agent_nodes, interactions, t_by_node):
        """The prioritized schedule's arrival, into, dwell, together and done
        for these routes (as `TracedTimingMPC` builds them)."""
        from ._ext.goc_mpc import AgentInteraction

        graph = self.graph
        # Graph nodes only: park entries (ids <= -2) have no orderings or dwell.
        owned = {v for nodes in agent_nodes for v in nodes if v >= 0}
        min_tau = dict(graph.edge_min_tau_map)

        def separation(u, v):
            return graph.get_node_dwell(u) + float(min_tau.get((u, v), 0.0))

        into = {}
        for u in range(graph.structure.num_nodes):
            for edge in graph.structure.neighbors(u):
                if edge.label is True and edge.to in owned:
                    into.setdefault(edge.to, []).append((u, separation(u, edge.to)))
        together = {}
        for a, nodes in enumerate(agent_nodes):
            for v in nodes:
                if v >= 0:
                    together.setdefault(v, set()).add((a, v))
        groups = [g for g in together.values() if len(g) > 1]
        for it in interactions:
            if it.node_u < 0 or it.node_v < 0:
                continue
            if it.type == AgentInteraction.Type.EQUAL and it.agent_i != it.agent_j:
                groups.append({(it.agent_i, int(it.node_u)), (it.agent_j, int(it.node_v))})
            elif it.type == AgentInteraction.Type.LESS_THAN and int(it.node_v) in owned:
                into.setdefault(int(it.node_v), []).append((int(it.node_u), separation(it.node_u, it.node_v)))
        rank = {v: k for nodes in agent_nodes for k, v in enumerate(nodes) if v >= 0}
        arrival = ({v: float(t_by_node[v]) for v in owned} if len(t_by_node) > max(owned, default=-1)
                   else {v: float(k) for v, k in rank.items()})
        done = {}
        for us in into.values():
            for u, _sep in us:
                if u not in owned:
                    when = (self._completed[u] if u in self._completed
                            else self._arrivals[u] - self._now if u in self._arrivals else None)
                    if when is not None:
                        done[u] = float(when)
        return dict(arrival=arrival, into=into, dwell={v: graph.get_node_dwell(v) for v in owned},
                    together=groups, done=done)

    def _store_schedule(self):
        """Stores the kept schedule from `_elapsed` on as the solution."""
        wps, vs, deltas, ids, v_now = [], [], [], [], []
        for i, knots in enumerate(self.last_schedule.knots):
            ahead = [k for k in knots[1:] if k.t > self._elapsed + 1e-9]
            dim = self.graph.robot_ambient_dim(i)
            v_now.append(velocity_at(knots, self._elapsed))
            if not ahead:
                wps.append(np.zeros((0, dim)))
                vs.append(np.zeros((0, dim)))
                deltas.append(np.zeros(0))
                ids.append([])
                continue
            wps.append(np.stack([k.q for k in ahead]))
            vs.append(np.stack([k.v for k in ahead[:-1]]) if len(ahead) > 1 else np.zeros((0, dim)))
            deltas.append(np.diff(np.array([self._elapsed] + [k.t for k in ahead])))
            ids.append([max(k.node, -1) for k in ahead])  # a park entry: a synthetic row
        self._v_now = np.concatenate(v_now)
        self._timing.set_dense_solution(wps, vs, deltas, ids, self._var_assignments)

    # ------------------------------------------------------- controller cycles

    def set_time(self, t, completed=None):
        """The controller's clock now (s), and `completed`: {completed node:
        when it completed, s before now (<= 0)}, which the orderings out of it
        count from (else its arrival in an earlier schedule, else now)."""
        self._now = float(t)
        self._completed = dict(completed or {})

    keeps_plan = True

    def _needs_extension(self):
        nodes = self._problem["nodes"]
        for a, knots in enumerate(self.last_schedule.knots):
            if self._in_window[a] < len(nodes[a]) and knots[-1].t - self._elapsed < self.lead_time:
                return True
        return False

    def advance(self, elapsed, remaining_vertices):
        """Continues the kept schedule `elapsed` s on, extending its window
        when an agent runs short of scheduled motion; False (re-solve) if
        there is no schedule, a remaining node it reaches has been passed, or
        the extension can't commit its motions."""
        self.last_advance_failure = None
        if self.last_schedule is None or self.last_schedule.blocked is not None:
            self.last_advance_failure = "no schedule"
            return False
        self._elapsed += elapsed
        scheduled = {k.node for knots in self.last_schedule.knots for k in knots if k.node >= 0}
        ahead = {k.node for knots in self.last_schedule.knots for k in knots if k.node >= 0 and k.t > self._elapsed}
        passed = [int(v) for v in remaining_vertices if int(v) in scheduled and int(v) not in ahead]
        if passed:
            self.last_advance_failure = f"node {passed[0]} reached but not completed"
            return False
        self.last_planned_segments = self.last_reused_segments = self.last_failed_segments = 0
        self.last_failed_arcs = []
        self.last_traced = []
        if self._needs_extension() and self._grow():
            self.extensions += 1
            motions, blocked = self._schedule_window()
            self._commit(motions, blocked)
            if blocked is not None:
                self.last_advance_failure = f"extension blocked: {blocked}"
                return False
        self._store_schedule()
        return True

    # GraphTimingMPC-compatible duck-typed surface, from the stored solution.

    def get_agent_spline_length(self, agent):
        return self._timing.get_agent_spline_length(agent)

    def get_agent_spline_nodes(self, agent):
        return self._timing.get_agent_spline_nodes(agent)

    def set_progressed_time(self, delta, tau_cutoff):
        return self._timing.set_progressed_time(delta, tau_cutoff)

    def fill_cubic_splines(self, splines, x0, v0):
        if self._v_now is not None:
            v0 = self._v_now  # the schedule's own velocity now (at rest after a solve)
        return self._timing.fill_cubic_splines(splines, x0, v0)

    def get_next_taus(self):
        return self._timing.get_next_taus()

    def get_next_nodes(self):
        return self._timing.get_next_nodes()

    def view_wps_list(self):
        return self._timing.view_wps_list()

    def view_vs_list(self):
        return self._timing.view_vs_list()

    def view_time_deltas_list(self):
        return self._timing.view_time_deltas_list()

    def view_agent_dwells_list(self):
        return self._timing.view_agent_dwells_list()

    def view_agent_nodes_list(self):
        return self._timing.view_agent_nodes_list()

    def view_agent_spline_length_map(self):
        return self._timing.view_agent_spline_length_map()

    def get_last_solve_time(self):
        return self._timing.get_last_solve_time()

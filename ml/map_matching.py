"""
HMM Map-Matching against an offline OpenStreetMap road graph.

Offline prep (once, on desktop):
    osmium extract → pyrosm → networkx DiGraph, pickled to `roads.pkl`
    and bundled with the app (a city like Delhi ≈ 40 MB).

Online (1 Hz during outage, 0.2 Hz with GNSS):
    States      = candidate road segments within r = 3σ_pos of the estimate
    Emission    = N(perp_distance; 0, σ_pos)
    Transition  = exp(-|route_dist - straight_dist| / β)  (Newson & Krumm 2009)
                  × heading agreement between IMU yaw and segment bearing
    Viterbi over a sliding window of the last 10 states → most likely segment
    → passed to IDRFilter.update_map_match()

The heading term is what makes this work in tunnels: GNSS is gone but the gyro
still knows we did NOT take the exit ramp.
"""
from __future__ import annotations

import math
import pickle
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Segment:
    u: int
    v: int
    a: np.ndarray   # start (E, N)
    b: np.ndarray   # end   (E, N)

    def project(self, p: np.ndarray):
        d = self.b - self.a
        t = float(np.clip(((p - self.a) @ d) / (d @ d + 1e-9), 0, 1))
        q = self.a + t * d
        return q, float(np.linalg.norm(p - q))

    def bearing(self) -> float:
        d = self.b - self.a
        return math.atan2(d[0], d[1])


class HMMMapMatcher:
    def __init__(self, graph_pkl: str, sigma_pos: float = 6.0, beta: float = 5.0):
        with open(graph_pkl, "rb") as f:
            self.G: nx.DiGraph = pickle.load(f)
        self.sigma, self.beta = sigma_pos, beta
        self.segments: list[Segment] = []
        mids = []
        for u, v, data in self.G.edges(data=True):
            a = np.array(self.G.nodes[u]["en"])
            b = np.array(self.G.nodes[v]["en"])
            self.segments.append(Segment(u, v, a, b))
            mids.append((a + b) / 2)
        self.tree = cKDTree(np.array(mids))
        self.history: list[tuple[np.ndarray, float]] = []   # (pos, heading)
        self.window = 10

    def candidates(self, p: np.ndarray, r: float):
        return [self.segments[i] for i in self.tree.query_ball_point(p, r)]

    def _emission(self, seg: Segment, p: np.ndarray, heading: float) -> float:
        _, d = seg.project(p)
        dh = (seg.bearing() - heading + math.pi) % (2 * math.pi) - math.pi
        return math.exp(-0.5 * (d / self.sigma) ** 2) * math.exp(-0.5 * (dh / math.radians(25)) ** 2)

    def _transition(self, s1: Segment, s2: Segment, p1: np.ndarray, p2: np.ndarray) -> float:
        if s1.v == s2.u or (s1.u, s1.v) == (s2.u, s2.v):
            route = float(np.linalg.norm(p2 - p1))
        else:
            try:
                route = nx.shortest_path_length(self.G, s1.v, s2.u, weight="length")
                route += float(np.linalg.norm(p1 - s1.b) + np.linalg.norm(p2 - s2.a))
            except nx.NetworkXNoPath:
                return 1e-9
        straight = float(np.linalg.norm(p2 - p1))
        return math.exp(-abs(route - straight) / self.beta)

    def match(self, pos: np.ndarray, heading: float, sigma_pos: float | None = None) -> Segment | None:
        self.sigma = sigma_pos or self.sigma
        self.history.append((pos, heading))
        self.history = self.history[-self.window:]

        layers = [self.candidates(p, 3 * self.sigma + 10) for p, _ in self.history]
        if not layers[-1]:
            return None

        # Viterbi
        prev_scores = {id(s): math.log(self._emission(s, *self.history[0]) + 1e-12) for s in layers[0]}
        prev_segs = {id(s): s for s in layers[0]}
        back = []
        for k in range(1, len(layers)):
            p_prev, _ = self.history[k - 1]
            p_cur, h_cur = self.history[k]
            scores, segs, bp = {}, {}, {}
            for s2 in layers[k]:
                em = math.log(self._emission(s2, p_cur, h_cur) + 1e-12)
                best, arg = -1e18, None
                for sid, s1 in prev_segs.items():
                    sc = prev_scores[sid] + math.log(self._transition(s1, s2, p_prev, p_cur) + 1e-12)
                    if sc > best:
                        best, arg = sc, sid
                scores[id(s2)] = best + em
                segs[id(s2)] = s2
                bp[id(s2)] = arg
            back.append(bp)
            prev_scores, prev_segs = scores, segs

        best_id = max(prev_scores, key=prev_scores.get)
        return prev_segs[best_id]


def build_graph_from_osm(pbf_path: str, out_pkl: str, origin_latlon: tuple[float, float]):
    """One-off desktop step: OSM .pbf -> projected DiGraph pickle."""
    from pyrosm import OSM  # heavy dependency, desktop only

    osm = OSM(pbf_path)
    nodes, edges = osm.get_network(network_type="driving", nodes=True)
    lat0, lon0 = origin_latlon
    k = 111_320.0

    def to_en(lat, lon):
        return ((lon - lon0) * k * math.cos(math.radians(lat0)), (lat - lat0) * k)

    G = nx.DiGraph()
    for _, n in nodes.iterrows():
        G.add_node(n["id"], en=to_en(n["lat"], n["lon"]))
    for _, e in edges.iterrows():
        G.add_edge(e["u"], e["v"], length=e["length"])
        if e.get("oneway") not in ("yes", True):
            G.add_edge(e["v"], e["u"], length=e["length"])
    with open(out_pkl, "wb") as f:
        pickle.dump(G, f)

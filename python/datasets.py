"""Loading the graphs of the paper.

* The six benchmark datasets of Haddadan et al. (Guns, Math, Tech, Abortion, PolBlog,
  Sociology) come with the partition R/B and are read with `LoadData` of the code of Adriaens
  et al. (python/baselines/upstream, see python/baselines/PROVENANCE.md), which the baselines
  also use. `load_benchmark` wraps it.
* The large graphs (S-br, Twitter, Gplus) have no partition. `LargeGraph` reads an edge list
  and assigns R and B either at random (80% of the nodes to R, with random.seed(1000)), or with
  METIS (a node-balanced bipartition of the undirected graph).

In both cases the graph is restricted to its largest (strongly) connected component and nodes
without neighbours are removed. Node indices are positions in list(G.nodes()): the adjacency
matrix nx.adjacency_matrix(G) and the colors returned by `colors_of` follow that order.
"""
import os
import random

import networkx as nx
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("PARITY_DATA_DIR", os.path.join(REPO, "data"))

# Names used by the paper (Table 2) for the dataset keys of the code.
BENCHMARK = {"guns": "Guns", "math_tech": "Math", "tech_mil": "Tech", "abortion": "Abortion",
             "polblogs": "PolBlog", "sociology": "Sociology"}
# raw edge lists of the large graphs, in DATA_DIR/large/ (see download_data.py)
LARGE = {"soc-brightkite": "soc-brightkite.mtx", "twitter_combined": "twitter_combined.txt",
         "gplus_combined": "gplus_combined.txt"}


def load_benchmark(topic, directed=False):
    """One of the six benchmark datasets, through LoadData of the code of Adriaens et al."""
    from load_data import LoadData  # python/baselines/upstream
    return LoadData(topic, uniform=True, directed=directed, retainOrig=False, data_dir=DATA_DIR)


class LargeGraph(object):
    """A large graph with a random (part=0) or METIS (part=1) partition into R and B.

    Attributes: G (networkx graph) and id_color ({node: 'red' | 'blue'})."""

    def __init__(self, path, directed=False, part=0):
        self.path = path
        map_ids = {}
        next_id = 0
        edges = []
        colors = {}
        random.seed(1000)
        p = 0.8  # fraction of the nodes assigned to R by the random partition
        if part == 0:
            for line in open(path, 'r'):
                chunks = line.strip().split(" ")
                src, dst = int(chunks[0]), int(chunks[1])
                if src == dst:
                    continue
                if not directed and src > dst:
                    src, dst = dst, src
                for node in (src, dst):
                    if node not in map_ids:
                        map_ids[node] = next_id
                        colors[next_id] = 'red' if random.random() < p else 'blue'
                        next_id += 1
                edges.append([map_ids[src], map_ids[dst], 1])
        elif part == 1:
            import pymetis
            for line in open(path, 'r'):
                chunks = line.strip().split(" ")
                src, dst = int(chunks[0]), int(chunks[1])
                if src == dst:
                    continue
                if not directed and src > dst:
                    src, dst = dst, src
                for node in (src, dst):
                    if node not in map_ids:
                        map_ids[node] = next_id
                        next_id += 1
                edges.append([map_ids[src], map_ids[dst], 1])
            adjacency = [[] for _ in range(next_id)]
            for u, v, _w in edges:
                adjacency[u].append(v)
                adjacency[v].append(u)
            _ncuts, membership = pymetis.part_graph(2, adjacency=adjacency)
            for nid, memb in enumerate(membership):
                colors[nid] = 'red' if memb == 0 else 'blue'
        else:
            raise ValueError("part must be 0 (random) or 1 (METIS)")
        self.id_name = map_ids
        self.id_color = colors
        self.edges = edges
        self.G = self._build_graph(directed)

    def _build_graph(self, directed):
        G = nx.DiGraph() if directed else nx.Graph()
        for source, target, weight in self.edges:
            G.add_edge(source, target, weight=weight)
        if directed:
            comps = sorted(nx.strongly_connected_components(G), key=len, reverse=True)
        else:
            comps = sorted(nx.connected_components(G), key=len, reverse=True)
        G1 = G.subgraph(comps[0]).copy()
        # remove nodes without neighbours, repeatedly
        to_remove = [n for n in G1.nodes() if len(G1[n]) == 0]
        while len(to_remove) > 0:
            G1.remove_nodes_from(to_remove)
            to_remove = [n for n in G1.nodes() if len(G1[n]) == 0]
        for e in G1.edges():
            G1[e[0]][e[1]]['weight'] = 1
        print("graph:", self.path, "nodes", G1.number_of_nodes(), "edges", G1.number_of_edges())
        return G1


def colors_of(data):
    """Index maps and the color of every node, in the order of list(data.G.nodes())."""
    G = data.G
    node_index = {n: i for i, n in enumerate(list(G.nodes()))}
    index_node = {i: n for n, i in node_index.items()}
    labels = np.array([index_node[i] for i in range(len(index_node))])
    colors = np.array([data.id_color[index_node[i]] for i in range(len(index_node))])
    return node_index, index_node, labels, colors

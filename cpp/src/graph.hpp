// CSR graph and instance I/O for the PARITY C++ driver.
//
// An *instance* is a graph G=(V,E) plus a 2-colouring of V into R (red) and B (blue),
// exactly the input of probl:ournewProbl. Everything downstream (PARITY, the tractable
// diagnostics, the hitting times) reads the graph only through out-neighbourhoods, since
// that is all the transition matrix P ever needs.
//
// One structural fact from the paper is used everywhere and is worth stating once here
// (obs:blue-does-not-matter): a feasible solution is a *vector* x over R, and
// inserting the edge (i,b) with b in B changes the walk only through the denominator
// deg_G(i)+x_i of row i. No red-red arc is ever added. So no code in this project ever
// mutates the graph: the graph is immutable and a solution is carried as the integer
// vector x. That makes re-evaluating a solution (hitting times included) as cheap as
// re-reading degrees, and it is why the reference greedy in hitting.hpp is affordable.
#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace parity {

using Node = int32_t;
using Idx = int64_t;

// Out-edge CSR. Undirected instances store both orientations, so row(u) is always "the
// nodes a walk standing at u can step to", for directed and undirected graphs alike.
struct Graph {
    bool directed = false;
    Node n = 0;
    std::vector<Idx> off;    // size n+1
    std::vector<Node> adj;   // sorted within each row, no self-loops, deduplicated

    Idx outdeg(Node u) const { return off[u + 1] - off[u]; }
    const Node* nbr_begin(Node u) const { return adj.data() + off[u]; }
    const Node* nbr_end(Node u) const { return adj.data() + off[u + 1]; }
    Idx arcs() const { return static_cast<Idx>(adj.size()); }
    bool has_arc(Node u, Node v) const {
        return std::binary_search(nbr_begin(u), nbr_end(u), v);
    }
};

// Builds CSR from an arc/edge list. Self-loops are dropped and parallel edges collapsed:
// the walk models of Def 4.2 are defined on simple graphs, and the Python pipeline also
// feeds simple graphs (the loader of python/datasets.py collapses multiplicities into a weight it then
// overwrites with 1 for the uniform walk).
inline Graph build_graph(Node n, const std::vector<std::pair<Node, Node>>& edges, bool directed) {
    Graph G;
    G.directed = directed;
    G.n = n;
    std::vector<std::pair<Node, Node>> arcs;
    arcs.reserve(directed ? edges.size() : 2 * edges.size());
    for (const auto& e : edges) {
        if (e.first == e.second) continue;
        if (e.first < 0 || e.second < 0 || e.first >= n || e.second >= n)
            throw std::runtime_error("edge endpoint out of range: " + std::to_string(e.first) +
                                     " " + std::to_string(e.second) + " (n=" + std::to_string(n) + ")");
        arcs.emplace_back(e.first, e.second);
        if (!directed) arcs.emplace_back(e.second, e.first);
    }
    std::sort(arcs.begin(), arcs.end());
    arcs.erase(std::unique(arcs.begin(), arcs.end()), arcs.end());
    G.off.assign(n + 1, 0);
    for (const auto& a : arcs) G.off[a.first + 1]++;
    for (Node u = 0; u < n; ++u) G.off[u + 1] += G.off[u];
    G.adj.resize(arcs.size());
    // arcs is sorted by (tail, head), so copying heads in order leaves each row sorted.
    for (size_t k = 0; k < arcs.size(); ++k) G.adj[k] = arcs[k].second;
    return G;
}

inline Graph reverse_graph(const Graph& G) {
    if (!G.directed) return G;  // symmetric already
    std::vector<std::pair<Node, Node>> arcs;
    arcs.reserve(G.adj.size());
    for (Node u = 0; u < G.n; ++u)
        for (const Node* p = G.nbr_begin(u); p != G.nbr_end(u); ++p) arcs.emplace_back(*p, u);
    return build_graph(G.n, arcs, true);
}

struct Instance {
    Graph G;
    std::vector<uint8_t> is_red;  // 1 = red (in R), 0 = blue (in B)
    std::vector<Node> R, B;       // ascending; PARITY's blue-candidate order depends on B's order
    std::string name;

    void index() {
        R.clear();
        B.clear();
        for (Node v = 0; v < G.n; ++v) (is_red[v] ? R : B).push_back(v);
    }
    Idx n_red() const { return static_cast<Idx>(R.size()); }
    Idx n_blue() const { return static_cast<Idx>(B.size()); }
};

// ---------------------------------------------------------------------------------------
// File formats. Deliberately minimal so that both the generator (gen.hpp) and the Python
// exporter (tools/export_instance.py, which reuses the loader of python/datasets.py so the C++ side never has
// to re-implement the .tsv/METIS loading) write the same two files:
//
//   <prefix>.edges   "u v" per line, 0-indexed, '#' comments ignored. For an undirected
//                    instance each edge may appear once; build_graph symmetrises.
//   <prefix>.colors  either one token per line ('r'/'red'/0 vs 'b'/'blue'/1) for node
//                    id = line number, or "id color" pairs in any order.
// ---------------------------------------------------------------------------------------

inline bool parse_color_token(const std::string& tok, uint8_t& red_out) {
    std::string t;
    for (char c : tok) t += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (t == "r" || t == "red" || t == "0") { red_out = 1; return true; }
    if (t == "b" || t == "blue" || t == "1") { red_out = 0; return true; }
    return false;
}

inline Instance read_instance(const std::string& edges_path, const std::string& colors_path,
                              bool directed) {
    std::ifstream ef(edges_path);
    if (!ef) throw std::runtime_error("cannot open " + edges_path);
    std::vector<std::pair<Node, Node>> edges;
    Node maxid = -1;
    std::string line;
    while (std::getline(ef, line)) {
        if (line.empty() || line[0] == '#' || line[0] == '%') continue;
        std::istringstream is(line);
        long long u, v;
        if (!(is >> u >> v)) continue;
        edges.emplace_back(static_cast<Node>(u), static_cast<Node>(v));
        maxid = std::max<Node>(maxid, static_cast<Node>(std::max(u, v)));
    }

    std::ifstream cf(colors_path);
    if (!cf) throw std::runtime_error("cannot open " + colors_path);
    std::vector<std::pair<Node, uint8_t>> colors;
    Node lineno = 0;
    while (std::getline(cf, line)) {
        if (line.empty() || line[0] == '#' || line[0] == '%') continue;
        std::istringstream is(line);
        std::string a, b;
        is >> a;
        uint8_t red = 0;
        if (is >> b) {  // "id color"
            if (!parse_color_token(b, red))
                throw std::runtime_error("bad colour token '" + b + "' in " + colors_path);
            Node id = static_cast<Node>(std::stoll(a));
            colors.emplace_back(id, red);
            maxid = std::max(maxid, id);
        } else {  // colour of node id = line number
            if (!parse_color_token(a, red))
                throw std::runtime_error("bad colour token '" + a + "' in " + colors_path);
            colors.emplace_back(lineno, red);
            maxid = std::max(maxid, lineno);
        }
        ++lineno;
    }

    Instance inst;
    Node n = maxid + 1;
    inst.G = build_graph(n, edges, directed);
    inst.is_red.assign(n, 0);
    std::vector<uint8_t> seen(n, 0);
    for (const auto& c : colors) {
        inst.is_red[c.first] = c.second;
        seen[c.first] = 1;
    }
    for (Node v = 0; v < n; ++v)
        if (!seen[v])
            throw std::runtime_error("node " + std::to_string(v) + " has no colour in " + colors_path);
    inst.index();
    if (inst.R.empty() || inst.B.empty())
        throw std::runtime_error("instance needs a non-empty R and a non-empty B");
    return inst;
}

inline void write_instance(const Instance& inst, const std::string& prefix,
                           const std::string& header = "") {
    std::ofstream ef(prefix + ".edges");
    if (!ef) throw std::runtime_error("cannot write " + prefix + ".edges");
    if (!header.empty()) ef << "# " << header << "\n";
    ef << "# n=" << inst.G.n << " arcs=" << inst.G.arcs() << " directed=" << (inst.G.directed ? 1 : 0)
       << "\n";
    for (Node u = 0; u < inst.G.n; ++u)
        for (const Node* p = inst.G.nbr_begin(u); p != inst.G.nbr_end(u); ++p)
            // For an undirected instance each edge is stored twice; emit only u<v so the
            // file round-trips to the same graph.
            if (inst.G.directed || u < *p) ef << u << " " << *p << "\n";
    std::ofstream cf(prefix + ".colors");
    if (!cf) throw std::runtime_error("cannot write " + prefix + ".colors");
    for (Node v = 0; v < inst.G.n; ++v) cf << (inst.is_red[v] ? "r" : "b") << "\n";
}

// ---------------------------------------------------------------------------------------
// Components. Needed because parity() restricts the objective weighting alpha to the
// largest (strongly) connected component of the red-induced subgraph whenever alpha is the
// stationary distribution -- that is the only impDist that needs an irreducible chain
// (python/parity.py).
// ---------------------------------------------------------------------------------------

// Connected components of the subgraph induced by `nodes` (undirected view of it).
// Returns a labelling aligned with `nodes` and the number of components.
inline int components_undirected(const Graph& G, const std::vector<Node>& nodes,
                                 const std::vector<int32_t>& pos, std::vector<int>& comp) {
    comp.assign(nodes.size(), -1);
    int nc = 0;
    std::vector<size_t> stack;
    for (size_t s = 0; s < nodes.size(); ++s) {
        if (comp[s] >= 0) continue;
        comp[s] = nc;
        stack.push_back(s);
        while (!stack.empty()) {
            size_t k = stack.back();
            stack.pop_back();
            Node u = nodes[k];
            for (const Node* p = G.nbr_begin(u); p != G.nbr_end(u); ++p) {
                int32_t q = pos[*p];
                if (q >= 0 && comp[q] < 0) {
                    comp[q] = nc;
                    stack.push_back(static_cast<size_t>(q));
                }
            }
        }
        ++nc;
    }
    return nc;
}

// Iterative Tarjan over the subgraph induced by `nodes` (arcs kept as directed).
inline int scc_directed(const Graph& G, const std::vector<Node>& nodes,
                        const std::vector<int32_t>& pos, std::vector<int>& comp) {
    const size_t m = nodes.size();
    comp.assign(m, -1);
    std::vector<int64_t> low(m, 0), num(m, -1);
    std::vector<uint8_t> on_stack(m, 0);
    std::vector<size_t> stk, path;
    std::vector<const Node*> it(m, nullptr);
    int64_t counter = 0;
    int nc = 0;
    for (size_t s = 0; s < m; ++s) {
        if (num[s] >= 0) continue;
        path.push_back(s);
        num[s] = low[s] = counter++;
        stk.push_back(s);
        on_stack[s] = 1;
        it[s] = G.nbr_begin(nodes[s]);
        while (!path.empty()) {
            size_t v = path.back();
            if (it[v] != G.nbr_end(nodes[v])) {
                Node w_node = *it[v]++;
                int32_t q = pos[w_node];
                if (q < 0) continue;
                size_t w = static_cast<size_t>(q);
                if (num[w] < 0) {
                    num[w] = low[w] = counter++;
                    stk.push_back(w);
                    on_stack[w] = 1;
                    it[w] = G.nbr_begin(nodes[w]);
                    path.push_back(w);
                } else if (on_stack[w]) {
                    low[v] = std::min(low[v], num[w]);
                }
            } else {
                path.pop_back();
                if (!path.empty()) low[path.back()] = std::min(low[path.back()], low[v]);
                if (low[v] == num[v]) {
                    while (true) {
                        size_t w = stk.back();
                        stk.pop_back();
                        on_stack[w] = 0;
                        comp[w] = nc;
                        if (w == v) break;
                    }
                    ++nc;
                }
            }
        }
    }
    return nc;
}

// Multi-source BFS from B over the reversed graph: d_H(i,B) for every i simultaneously,
// which is how the paper prescribes computing the escape radius hor_R. `rev` must
// be reverse_graph(G) (== G when undirected). Unreachable nodes get -1.
inline std::vector<Idx> dist_to_blue(const Graph& rev, const std::vector<uint8_t>& is_red) {
    std::vector<Idx> dist(rev.n, -1);
    std::deque<Node> q;
    for (Node v = 0; v < rev.n; ++v)
        if (!is_red[v]) {
            dist[v] = 0;
            q.push_back(v);
        }
    while (!q.empty()) {
        Node u = q.front();
        q.pop_front();
        for (const Node* p = rev.nbr_begin(u); p != rev.nbr_end(u); ++p)
            if (dist[*p] < 0) {
                dist[*p] = dist[u] + 1;
                q.push_back(*p);
            }
    }
    return dist;
}

}  // namespace parity

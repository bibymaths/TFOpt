"""Directed TF-to-mRNA graphs; signs describe contributions, not alpha signs."""
import html
import numpy as np
import networkx as nx
from .workbook import require_columns


def build_network(edges, knockout=None, *, mode='contribution', min_alpha=0., tfs=None, targets=None, removed_tf=None):
    require_columns(edges, ['mRNA', 'TF', 'alpha'], 'Network edges')
    if mode not in ('alpha', 'contribution', 'knockout') or min_alpha < 0:
        raise ValueError('Invalid network mode or alpha threshold')
    deltas = {} if knockout is None else {(r.mRNA, r.TF): float(r.delta_auc) for r in knockout.itertuples()}
    graph = nx.DiGraph()
    for row in edges.to_dict('records'):
        tf, gene, alpha = str(row['TF']), str(row['mRNA']), float(row['alpha'])
        if alpha < min_alpha or (tfs and tf not in tfs) or (targets and gene not in targets) or tf == removed_tf:
            continue
        effect = deltas.get((gene, tf), np.nan) if mode == 'knockout' else float(row.get('signed_auc', np.nan))
        sign = int(np.sign(effect)) if np.isfinite(effect) else None
        width = abs(alpha) if mode == 'alpha' or not np.isfinite(effect) else abs(effect)
        source, target = f'tf::{tf}', f'target::{gene}'
        graph.add_node(source, kind='TF', label=tf, color='#4051b5')
        graph.add_node(target, kind='mRNA', label=gene, color='#dd9f33')
        label = f'alpha={alpha:.4g}; ' + (f"{'delta AUC' if mode == 'knockout' else 'signed contribution AUC'}={effect:.4g}" if np.isfinite(effect) else 'signal effect unavailable')
        graph.add_edge(source, target, alpha=alpha, effect=effect if np.isfinite(effect) else None,
                       sign=sign, weight=width, color='#249269' if sign == 1 else '#c23c4b' if sign == -1 else '#888888', label=label)
    return graph


def render_gravis(graph, node_size=12, edge_scale=1., edge_labels=False):
    """Return self-contained interactive HTML; unavailable signals remain labelled."""
    if not graph:
        return '<p>No TF–target edges match the selected filters.</p>'
    import gravis
    graph = nx.relabel_nodes(graph, {node: html.escape(str(node), quote=True) for node in graph.nodes})
    maximum = max([d['weight'] for *_, d in graph.edges(data=True)] + [1e-12])
    for node, data in graph.nodes(data=True):
        data['label'] = html.escape(data['label'])
        data['size'] = node_size + 2*np.log1p(graph.degree(node))
    for _, _, data in graph.edges(data=True):
        data['size'] = 1 + edge_scale*5*data['weight']/maximum
        data['hover'] = html.escape(data['label'])
        data['label'] = html.escape(data['label']) if edge_labels else ''
    return gravis.d3(graph, use_node_size_normalization=False, use_edge_size_normalization=False,
                     node_hover_neighborhood=True, node_label_data_source='label',
                     show_edge_label=edge_labels, edge_label_data_source='label').to_html()

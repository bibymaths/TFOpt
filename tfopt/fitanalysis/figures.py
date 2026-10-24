"""Publication-quality TF-specific readout figures, without optimizer imports."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
from .networks import build_network
from .workbook import require_columns


def read_tables(directory):
    import pandas as pd
    names = ['regulatory_load', 'target_dominant_regulators', 'knockout_effects', 'edge_contributions', 'fit_quality']
    return {name: pd.read_csv(Path(directory)/f'tfopt_{name}.csv') for name in names}


def make_figures(tables, out_dir, formats=('png', 'svg'), dpi=300, top_n=25):
    if not formats or not set(formats).issubset({'png', 'svg', 'pdf'}) or dpi < 72 or top_n < 1:
        raise ValueError('Choose png/svg/pdf, dpi>=72 and top_n>=1')
    load, dominance, knockout, edges, fit = [tables[k] for k in ['regulatory_load', 'target_dominant_regulators', 'knockout_effects', 'edge_contributions', 'fit_quality']]
    for name, frame, columns in [('load', load, ['TF','n_targets','total_load_auc_abs','frac_beta_at_bound','activating_auc','suppressing_auc']),
                                 ('dominance', dominance, ['mRNA','dominant_overall_share']),
                                 ('knockout', knockout, ['mRNA','TF','delta_auc','peak_effect']),
                                 ('edges', edges, ['mRNA','TF','alpha','signed_auc']),
                                 ('fit', fit, ['mRNA','observed_auc','estimated_auc'])]:
        require_columns(frame, columns, name)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    def save(fig, name):
        fig.tight_layout()
        for extension in formats:
            path = out_dir/f'tfopt_{name}.{extension}'
            fig.savefig(path, dpi=dpi, bbox_inches='tight')
            files.append(path)
        plt.close(fig)
    def bar(frame, value, label, title, name):
        data = frame.dropna(subset=[value]).nlargest(top_n, value).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, max(3, .25*len(data)+1.5)))
        ax.barh(data[label].astype(str), data[value], color='#4051b5')
        ax.set(title=title, xlabel=value.replace('_', ' '))
        if data.empty:
            ax.text(.5,.5,'No complete signals',transform=ax.transAxes,ha='center')
        save(fig,name)
    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'savefig.dpi': dpi}):
        bar(load,'total_load_auc_abs','TF','TF regulatory load','regulatory_load_rankings')
        for x, title, name in [('n_targets','TF breadth versus routed load','breadth_vs_load'),
                               ('frac_beta_at_bound','Beta bound pressure versus load','beta_bound_pressure')]:
            fig,ax=plt.subplots(figsize=(6,4))
            valid=load.dropna(subset=[x,'total_load_auc_abs'])
            ax.scatter(valid[x],valid['total_load_auc_abs'])
            for row in valid.nlargest(top_n,'total_load_auc_abs').itertuples():
                ax.annotate(row.TF,(getattr(row,x),row.total_load_auc_abs),fontsize=7)
            ax.set(xlabel=x.replace('_',' '),ylabel='Absolute contribution AUC (minutes)',title=title)
            save(fig,name)
        fig,ax=plt.subplots(figsize=(6,4))
        ax.hist(dominance['dominant_overall_share'].dropna(),bins=20,color='#4051b5')
        ax.set(xlabel='Dominant TF absolute-contribution share',ylabel='Target count',title='Target regulatory dominance')
        save(fig,'dominance_distribution')
        fragility=knockout.groupby('mRNA',as_index=False)['peak_effect'].max()
        bar(fragility,'peak_effect','mRNA','Largest fixed-parameter TF-removal effect','target_sensitivity')
        fig,ax=plt.subplots(figsize=(6,4))
        ax.hist(knockout['delta_auc'].dropna(),bins=25,color='#4051b5');ax.axvline(0,color='black',lw=.8)
        ax.set(xlabel='Baseline AUC minus removal AUC (minutes)',ylabel='Edge count',title='Fixed-parameter TF-removal sensitivity')
        save(fig,'knockout_distribution')
        fig,ax=plt.subplots(figsize=(7,4))
        data=load.dropna(subset=['activating_auc','suppressing_auc']).head(top_n)
        ax.bar(data['TF'],data['activating_auc'],label='Positive contributions',color='#249269')
        ax.bar(data['TF'],data['suppressing_auc'],label='Negative contributions',color='#c23c4b')
        ax.set(ylabel='Signed contribution AUC (minutes)',title='Activating and suppressing signal components')
        ax.tick_params(axis='x',rotation=45);ax.legend(fontsize=7)
        save(fig,'activating_suppressing')
        fig,ax=plt.subplots(figsize=(6,4))
        valid=fit.dropna(subset=['observed_auc','estimated_auc'])
        ax.scatter(valid['observed_auc'],valid['estimated_auc'])
        if not valid.empty:
            limits=[min(valid['observed_auc'].min(),valid['estimated_auc'].min()),max(valid['observed_auc'].max(),valid['estimated_auc'].max())]
            ax.plot(limits,limits,color='black',lw=.8)
        ax.set(xlabel='Observed mRNA AUC',ylabel='Estimated mRNA AUC',title='Workbook fit magnitude')
        save(fig,'observed_estimated_auc')
        for mode in ['contribution','knockout']:
            graph=build_network(edges,knockout,mode=mode)
            fig,ax=plt.subplots(figsize=(10,6))
            if graph:
                tfs=[n for n,d in graph.nodes(data=True) if d['kind']=='TF']
                pos=nx.bipartite_layout(graph,tfs,align='vertical')
                nx.draw_networkx(graph,pos,ax=ax,labels=nx.get_node_attributes(graph,'label'),
                    node_color=[d['color'] for _,d in graph.nodes(data=True)],node_size=700,font_size=8,
                    edge_color=[d['color'] for *_,d in graph.edges(data=True)],arrows=True,arrowsize=16)
            else:
                ax.text(.5,.5,'No TF–target edges',ha='center',transform=ax.transAxes)
            ax.set_title('TF → target gene: '+mode+' sign');ax.axis('off')
            save(fig,'network_'+mode)
    return files

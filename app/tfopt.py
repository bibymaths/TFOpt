"""Read-only TFOpt dashboard following KinOpt app/kinopt.py at pinned 78fb06e.

Run with `pixi run -e viz tfopt-dashboard`. Analyses use TFOpt-owned helpers;
there is no fitting, result editing or production configuration mutation here.
"""
from pathlib import Path
import sys

# Streamlit prepends app/ to sys.path, where tfopt.py would shadow this
# checkout's tfopt package. Resolve imports from the same repository root.
_ROOT = str(Path(__file__).resolve().parents[1])
if not sys.path or sys.path[0] != _ROOT:
    if _ROOT in sys.path:
        sys.path.remove(_ROOT)
    sys.path.insert(0, _ROOT)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from tfopt.fitanalysis.workbook import analysis_config, load_workbook
from tfopt.fitanalysis.regulatory import analyze, remove_regulator
from tfopt.fitanalysis.networks import build_network, render_gravis


@st.cache_data(show_spinner=False)
def load_data(workbook_bytes, input1_bytes, input3_bytes, times, lower, upper, tolerance, early, late, renormalize,
              ms_times=None, ms_alignment='by_time'):
    workbook = load_workbook(workbook_bytes, times)
    return analyze(workbook, input1_bytes, input3_bytes, lower_bound=lower, upper_bound=upper,
                   bound_tol=tolerance, n_early=early, n_late=late, renormalize=renormalize,
                   ms_time_points=ms_times, ms_alignment=ms_alignment)


def main():
    st.set_page_config(page_title='TFOpt regulatory analysis', layout='wide')
    st.title('TFOpt regulatory analysis')
    st.caption('Read-only fitted-model analysis · TF protein and phosphosite contributions to mRNA expression')
    cfg = analysis_config()
    with st.sidebar:
        st.header('Inputs')
        uploaded = st.file_uploader('TFOpt results workbook', type=['xlsx'])
        raw = st.file_uploader('Optional input1: raw TF signals', type=['csv'])
        fallback = st.file_uploader('Optional input3: full mRNA fallback signals', type=['csv'])
        configured = st.checkbox('Use configured result paths', value=False,
                                 help='Read existing files only; does not run optimization or modify configuration')
        st.header('Analysis parameters')
        time_text = st.text_input('RNA times (minutes; xN columns use this order)',
                                 ', '.join(map(str, cfg.get('time_points', [4,8,15,30,60,120,240,480,960]))))
        lower = st.number_input('Configured beta lower bound', value=float(cfg.get('lower_bound',-4.)))
        upper = st.number_input('Configured beta upper bound', value=float(cfg.get('upper_bound',4.)))
        tolerance = st.number_input('Bound-pressure tolerance', value=1e-6, min_value=0., format='%.2e')
        early = st.number_input('Early window: first samples', value=3, min_value=0, step=1)
        late = st.number_input('Late window: last samples', value=3, min_value=0, step=1)
        st.caption('Windows are non-overlapping; short series may have empty middle/late windows.')
        renormalize = st.checkbox('Removal: renormalize remaining alpha weights', value=False)
        st.header('Visualization')
        top_n = st.slider('Top regulators/targets', 1, 60, 20)
        export_format = st.selectbox('Plot export format', ['png','svg','jpeg','webp'])
        export_scale = st.slider('Raster export scale', 1, 6, 3)
        min_alpha = st.number_input('Network minimum alpha (display only)', min_value=0., value=0., step=.01)
        max_edges = st.slider('Maximum displayed network edges', 10, 1000, 250, step=10)
        node_size = st.slider('Network node size', 6, 30, 12)
        edge_scale = st.slider('Network edge width scale', .2, 3., 1.)
        edge_labels = st.checkbox('Network edge labels', value=False)
    try:
        data_dir = cfg['_root']/cfg['_paths'].get('data_dir','data')
        result_dir = cfg['_root']/cfg['_paths'].get('results_dir','results')
        workbook_bytes = uploaded.getvalue() if uploaded is not None else None
        input1_bytes = raw.getvalue() if raw is not None else None
        input3_bytes = fallback.getvalue() if fallback is not None else None
        if configured:
            if workbook_bytes is None:
                workbook_bytes = (result_dir/cfg.get('out_file','tfopt_results.xlsx')).read_bytes()
            if input1_bytes is None and (data_dir/cfg.get('input1','input1.csv')).is_file():
                input1_bytes = (data_dir/cfg.get('input1','input1.csv')).read_bytes()
            if input3_bytes is None and (data_dir/cfg.get('input3','input3.csv')).is_file():
                input3_bytes = (data_dir/cfg.get('input3','input3.csv')).read_bytes()
        if workbook_bytes is None:
            st.info('Upload a TFOpt workbook or select existing configured result paths to begin.')
            return
        times = tuple(float(t.strip()) for t in time_text.split(','))
        with st.spinner('Reading fitted TFOpt results and reconstructing available signals…'):
            result = load_data(workbook_bytes,input1_bytes,input3_bytes,times,lower,upper,tolerance,int(early),int(late),renormalize,
                               tuple(cfg.get('ms_time_points', [])) or None, cfg.get('ms_alignment', 'by_time'))
    except (ValueError, OSError, KeyError) as exc:
        st.error(f'Cannot analyze these inputs: {exc}')
        return
    workbook = result.workbook
    tables = result.tables
    export_config = {'displaylogo':False,'responsive':True,'toImageButtonOptions':{
        'format':export_format,'filename':'tfopt_regulatory_analysis','height':1000,'width':1600,'scale':export_scale}}
    def plot(fig, key):
        st.plotly_chart(fig, width='stretch', config=export_config, key=key)
    def table(frame, name):
        st.dataframe(frame, width='stretch', hide_index=True)
        st.download_button('Download '+name+' CSV', frame.to_csv(index=False).encode(), file_name='tfopt_'+name+'.csv',mime='text/csv',key='csv_'+name)
    st.warning('TF removal holds fitted parameters fixed; no model is refitted. Optional alpha renormalization redistributes remaining weight. These are computational sensitivity analyses, not experimental evidence of causality.')
    if result.warnings:
        with st.expander(f'Signal availability and reconstruction notices ({len(result.warnings)})',expanded=True):
            for warning in result.warnings:
                st.warning(warning)
    overview, tab_tables, visualizations, drilldown, networks = st.tabs(['Overview','Tables','Visualizations','Drilldown','Networks'])
    with overview:
        a,b,c,d=st.columns(4)
        a.metric('mRNA targets',len(workbook.observed));b.metric('Fitted TFs',len(result.components))
        c.metric('Regulatory edges',len(workbook.alpha));d.metric('Reconstructed targets',int(tables['target_dominant_regulators']['complete'].sum()))
        st.markdown('TF effects combine signed protein and phosphosite beta terms. Alpha weights route those effects to target genes; **clipping occurs only after contributions are summed**. Dominance uses contribution magnitudes, while activating/suppressing views retain their signs.')
        st.caption('AUC and load use actual minutes, including irregular sampling. All analysis uses the full fitted network; visualization filters do not alter predictions.')
        st.subheader('Top TF regulatory loads')
        st.dataframe(tables['regulatory_load'].head(top_n),width='stretch',hide_index=True)
        st.subheader('Workbook optimization results')
        st.dataframe(workbook.metrics,width='stretch',hide_index=True)
    with tab_tables:
        for name, frame in tables.items():
            st.subheader(name.replace('_',' ').capitalize())
            table(frame,name)
        table(workbook.alpha,'alpha_values');table(workbook.beta,'beta_values')
    with visualizations:
        load=tables['regulatory_load'].dropna(subset=['total_load_auc_abs'])
        if not load.empty:
            plot(px.bar(load.head(top_n),x='TF',y='total_load_auc_abs',title='TF regulatory load (absolute contribution AUC)'), 'loads')
            plot(px.scatter(load,x='n_targets',y='total_load_auc_abs',hover_name='TF',title='TF breadth versus load'),'breadth')
            plot(px.scatter(load,x='frac_beta_at_bound',y='total_load_auc_abs',hover_name='TF',title='Beta bound pressure versus load'),'pressure')
            signed=load.melt(id_vars='TF',value_vars=['activating_auc','suppressing_auc'],var_name='component',value_name='signed_auc')
            plot(px.bar(signed,x='TF',y='signed_auc',color='component',title='Positive and negative routed contributions'),'signed_load')
            window_load=load.melt(id_vars='TF',value_vars=['absolute_auc_early','absolute_auc_middle','absolute_auc_late'],var_name='window',value_name='absolute_auc')
            plot(px.bar(window_load,x='TF',y='absolute_auc',color='window',barmode='group',title='Early / middle / late routed contributions'),'window_load')
        else:
            st.info('Signal-based load plots require complete raw TF signals. Parameter and workbook fit tables remain available.')
        dominance=tables['target_dominant_regulators'].dropna(subset=['dominant_overall_share'])
        if not dominance.empty:
            plot(px.histogram(dominance,x='dominant_overall_share',title='Target dominance by absolute TF contribution'),'dominance')
        fit=tables['fit_quality'].dropna(subset=['MSE'])
        if not fit.empty:
            plot(px.bar(fit,x='mRNA',y='MSE',title='Workbook mRNA fit quality'),'fit')
            plot(px.scatter(fit,x='observed_auc',y='estimated_auc',hover_name='mRNA',title='Observed versus estimated mRNA magnitude'),'obs_est')
        residual=workbook.observed-workbook.estimated
        plot(go.Figure(go.Heatmap(z=residual.to_numpy(),x=workbook.times,y=residual.index,colorscale='RdBu',zmid=0)).update_layout(title='Observed minus estimated mRNA',xaxis_title='Time (minutes)'), 'residuals')
        ko=tables['knockout_effects'].dropna(subset=['delta_auc'])
        if not ko.empty:
            plot(px.histogram(ko,x='delta_auc',title='Fixed-parameter TF-removal delta AUC'),'knockout_distribution')
            sensitivity=ko.groupby('mRNA',as_index=False)['peak_effect'].max()
            plot(px.bar(sensitivity.nlargest(top_n,'peak_effect'),x='mRNA',y='peak_effect',title='Largest removal sensitivity per target'),'sensitivity')
            for sign,title in [(1,'Activating'),(-1,'Suppressing')]:
                selected=ko[ko['delta_auc']*sign>0].copy()
                selected['edge']=selected['TF']+' → '+selected['mRNA']
                selected=selected.iloc[np.argsort(-np.abs(selected['delta_auc'].to_numpy()))[:top_n]]
                if selected.empty:
                    st.info(f'No {title.lower()} removal effects in the current data.')
                else:
                    plot(px.bar(selected,x='edge',y='delta_auc',title=title+' fixed-parameter removal effects'),'ko_'+title)
            heatmap=ko.pivot(index='TF',columns='mRNA',values='delta_auc')
            plot(go.Figure(go.Heatmap(z=heatmap.to_numpy(),x=heatmap.columns,y=heatmap.index,colorscale='RdBu',zmid=0)).update_layout(title='TF × target removal sensitivity (missing edges left blank)'), 'ko_heatmap')
        if result.effects:
            tfs=list(result.effects)
            plot(go.Figure(go.Heatmap(z=np.stack([result.effects[tf] for tf in tfs]),x=workbook.times,y=tfs,colorscale='RdBu',zmid=0)).update_layout(title='Effective TF signals',xaxis_title='Time (minutes)'), 'effect_heatmap')
    with drilldown:
        if result.components:
            tf=st.selectbox('TF for protein/phosphosite drilldown',list(result.components))
            detail=result.components[tf]
            fig=go.Figure()
            for label,values in zip(detail['labels'],detail['values']):
                fig.add_scatter(x=workbook.times,y=values,name=label,mode='lines+markers')
            if tf in result.effects:
                fig.add_scatter(x=workbook.times,y=result.effects[tf],name='Total effective TF signal',line={'width':4})
            else:
                st.info('Effective TF signal unavailable: at least one required component is missing.')
            plot(fig.update_layout(title=tf+' weighted protein and phosphosite terms',xaxis_title='Time (minutes)'),'tf_detail')
            st.dataframe(tables['protein_phosphosite_components'].query('TF == @tf'),width='stretch',hide_index=True)
        gene=st.selectbox('mRNA target for contribution drilldown',list(result.targets))
        detail=result.targets[gene]
        fig=go.Figure()
        for label,values in [('Observed',detail['observed']),('Workbook Estimated',detail['estimated'])]:
            fig.add_scatter(x=workbook.times,y=values,name=label,mode='lines+markers')
        if detail['complete']:
            fig.add_scatter(x=workbook.times,y=detail['prediction'],name='Reconstructed clipped prediction',line={'width':3})
        for tf,values in list(zip(detail['tfs'],detail['contributions']))[:top_n]:
            fig.add_scatter(x=workbook.times,y=values,name=tf+' signed contribution',mode='lines')
        if detail['complete']:
            removed=st.selectbox('TF-removal trajectory preview', ['(none)',*detail['tfs']])
            if removed!='(none)':
                index=detail['tfs'].index(removed)
                values=remove_regulator(detail['contributions'],detail['alpha'],index,renormalize)
                fig.add_scatter(x=workbook.times,y=values,name='Remove '+removed+' (no refit)',line={'dash':'dash'})
        plot(fig.update_layout(title=gene+' fit and signed regulator contributions',xaxis_title='Time (minutes)'),'target_detail')
        st.dataframe(tables['knockout_effects'].query('mRNA == @gene'),width='stretch',hide_index=True)
    with networks:
        st.caption('Directed TF → mRNA edges. Alpha determines weight routing, not activation sign. Green/red reflect net signed contribution or knockout delta AUC; gray means neutral or unavailable.')
        tf_filter=st.multiselect('Display TFs',sorted(workbook.alpha['TF'].unique()))
        gene_filter=st.multiselect('Display target genes',sorted(workbook.alpha['mRNA'].unique()))
        removed=st.selectbox('Graph-only TF removal preview (tables unchanged)', ['(none)',*sorted(workbook.alpha['TF'].unique())])
        mode=st.selectbox('Network edge width', ['contribution','knockout','alpha'])
        edges=tables['edge_contributions']
        graph=build_network(edges,tables['knockout_effects'],mode=mode,min_alpha=min_alpha,tfs=tf_filter,targets=gene_filter,removed_tf=None if removed=='(none)' else removed)
        if graph.number_of_edges() > max_edges:
            ranked=sorted(graph.edges(data=True),key=lambda edge: edge[2]['alpha'],reverse=True)[:max_edges]
            graph=graph.edge_subgraph([(u,v) for u,v,_ in ranked]).copy()
        network_html=render_gravis(graph,node_size,edge_scale,edge_labels)
        st.iframe(network_html,height=650)
        st.download_button('Download interactive TF network HTML',network_html,file_name='tfopt_network.html',mime='text/html')
        for sign,title in [(1,'Activating contribution network'),(-1,'Suppressing contribution network')]:
            selected=[(u,v) for u,v,data in graph.edges(data=True) if data['sign']==sign]
            st.subheader(title if mode!='knockout' else title.replace('contribution','removal-effect'))
            st.iframe(render_gravis(graph.edge_subgraph(selected).copy(),node_size,edge_scale,edge_labels),height=400)


if __name__ == '__main__':
    main()

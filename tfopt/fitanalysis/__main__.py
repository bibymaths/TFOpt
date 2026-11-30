"""Regenerate TF-specific diagnostic figures from a result workbook."""
from tfopt.fitanalysis.helpers import Plotter

def main():
    from tfopt.local.config.constants import OUT_FILE, OUT_DIR  # read on use, not at import
    plotter=Plotter(OUT_FILE,OUT_DIR)
    for name in ('plot_alpha_distribution','plot_beta_barplots','plot_heatmap_abs_residuals',
                 'plot_goodness_of_fit','plot_kld','plot_pca','plot_boxplot_alpha','plot_boxplot_beta',
                 'plot_cdf_alpha','plot_cdf_beta','plot_time_wise_residuals'):
        getattr(plotter,name)()
if __name__=='__main__':
    main()

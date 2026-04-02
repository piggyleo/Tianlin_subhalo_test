import numpy as np
import autolens as al
import autofit as af
from dynesty.utils import resample_equal
import matplotlib.pyplot as plt
from os import path

def corner_corner(params_name, params_value, weights, true_values=None, median_values=None, lines=None):
    
    samples = resample_equal(params_value, weights)
    import corner
    levels = [1-np.exp(-0.5), 1-np.exp(-0.5*4), 1-np.exp(-0.5*9)]
    credible_level = 0.68 #0.68, 0.95, 0.997
    quantiles = [0.5-credible_level/2.0, 0.5, 0.5+credible_level/2.0]
    figure = corner.corner(
        samples,
        labels=params_name,
        levels=levels,
        truths=true_values,
        quantiles=quantiles,  #[0.16, 0.5, 0.84],
        show_titles=True,
        smooth=0.8,
        smooth1d=0.8,
        truth_color='red',
        title_kwargs={"fontsize": 12},
        label_kwargs={'fontsize': 14},
        title_fmt='.2f',
        **{'plot_datapoints': False, 'plot_density': True},
    )

    axes = figure.get_axes()
    for ax in axes:
        ax.tick_params(direction='in')
    for i in range(len(params_name)):
        if params_name[i] == '$M_{200}$':
            sigma1_lower = lines[1][i]
            sigma1_upper = lines[2][i]
            sigma1_lower = median_values[i] - sigma1_lower
            sigma1_upper = sigma1_upper - median_values[i]
            caption = f'{median_values[i]/1e10:.2f}'+'^{+'+f'{sigma1_upper/1e10:.2f}'+'}_{-'+f'{sigma1_lower/1e10:.2f}'+'}\,\cdot 10^{10}'
            ax = axes[int((len(lines)+1)*i)]
            ax.set_title(f'{params_name[i]} = ' + '$' + caption + '$', fontsize=12)
    return figure
    
def load_aggregator(result_dir, sqlite_name, system_name=None, fitname=None):
    # ===================================================
    # 读取result并生成aggregator
    # 可以读取已有的sqlite，如果没有，需要提供system_name和fitname，生成一个新的sqlite
    if path.exists(path.join(result_dir, 'sqlite', sqlite_name)) is True:
        print('')
        print(f'loading aggregator from {sqlite_name}...')
        print('')
        agg = af.Aggregator.from_database(
            filename=path.join(result_dir, 'sqlite', sqlite_name), completed_only=True
        )       
    else:
        print('creating new aggregator...')
        agg = af.Aggregator.from_database(
            filename=path.join(result_dir, 'sqlite', sqlite_name), completed_only=True
        )       
        agg.add_directory(directory=path.join(result_dir, system_name, fitname))
        
    agg.session.close()
    
    return agg

def samples_from_agg(aggregator, sigma_level_list=[-3, -1, 1, 3], index_list=None):
    
    for sample in aggregator.values('samples'):
        model = sample.model
        parameter_names = model.parameter_names
        parameter_values = np.array(sample.parameter_lists)
        weights = np.array(sample.weight_list)        
        if sigma_level_list is not None:
            nsigma_values = []
            for s in sigma_level_list:
                if s > 0:
                    nsigma_values.append(sample.values_at_upper_sigma(sigma=abs(s), as_instance=False))
                else:
                    nsigma_values.append(sample.values_at_lower_sigma(sigma=abs(s), as_instance=False))
            nsigma_values = np.array(nsigma_values)
        else: 
            nsigma_values = None
            
    if index_list is not None:
        parameter_names_filtered = []
        parameter_values_filtered = []
        for i in index_list:
            parameter_names_filtered.append(parameter_names[i])
        for values in parameter_values:
            values_filtered = []
            for i in index_list:
                values_filtered.append(values[i])
            parameter_values_filtered.append(np.array(values_filtered))
        if nsigma_values is not None:
            nsigma_values_filtered = []
            for values in nsigma_values:
                values_filtered = []
                for i in index_list:
                    values_filtered.append(values[i])
                nsigma_values_filtered.append(np.array(values_filtered))
            nsigma_values_filtered = np.array(nsigma_values_filtered)
        else:
            nsigma_values_filtered = None
        parameter_values_filtered = np.array(parameter_values_filtered)
        
        return parameter_names_filtered, parameter_values_filtered, weights, nsigma_values_filtered
    
    return parameter_names, parameter_values, weights, nsigma_values

def plot_corner(result_dir, sqlite_name, output_filename, true_values=None, system_name=None, fitname=None, sigma_level_list=[-3, -1, 0, 1, 3], index_list=None):
    
    agg = load_aggregator(result_dir, sqlite_name, system_name, fitname)
    parameter_names, parameter_values, weights, nsigma_values = samples_from_agg(agg, sigma_level_list, index_list)
    print(parameter_names)
    parameter_values[:,2] = np.log10(parameter_values[:,2])
    median_values = nsigma_values[2]
    nsigma_values = [nsigma_values[0], nsigma_values[1], nsigma_values[3], nsigma_values[4]]

    parameter_names[0] = r'$\text{centre}_0$'
    parameter_names[1] = r'$\text{centre}_1$'
    parameter_names[2] = '$\log{M_{200}}$'
    parameter_names[3] = '$\delta\log c\ /\ \sigma_{\log c}$'
    
    figure = corner_corner(parameter_names, parameter_values, weights, true_values, median_values, nsigma_values)
    
    figure.savefig(output_filename, bbox_inches="tight")
    
if __name__ == '__main__':
    
    result_dir = '/home/wkh/strong_lensing/outputs/Tianlin_mock'

    fit_name = 'subhalo[1]'
    instrument = 'Tianlin'
    system_name = f'subhalo_{instrument}_parametric_1e7_snr250'
    sqlite_name = f'{system_name}_{fit_name}.sqlite'
    true_values = [-0.45, -1.13, 7., 0]
    params_index_list = [7, 8, 9, 10]
    sigma_level_list = [-3, -1, 0, 1, 3]
    output_filename = f'corner_{system_name}_{fit_name}.png'
    plot_corner(result_dir, sqlite_name, output_filename, true_values, system_name, fit_name, sigma_level_list, params_index_list)
    print('Finish.')
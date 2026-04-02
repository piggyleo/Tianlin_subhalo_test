#%%
from os import path
import json

import autolens as al
import autolens.plot as aplt
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.rcParams['mathtext.fontset'] = 'cm'

from astropy.io import fits
from autogalaxy.cosmology.wrap import Planck15

'''
================ CONFIG ================
'''
# =====================================
# Free Params. Edit Settings Here
redshift_lens = 0.222
redshift_source = 0.609
sub_m200 = np.power(10, 7)
sub_c0 = -0.45
sub_c1 = -1.13
sub_q = 0.61
sub_phi = 131
sub_sigma = 0
satellite_boost_factor = 1

# lens_light_mode = 'only_lens_light'
lens_light_mode = 'default'
# lens_light_mode = 'no_lens_light'
subhalo_mode = True
instrument = 'Tianlin'
exposure_time = 4500 * 4
mock_data_ID = f'{instrument}_parametric_1e7_snr250'

data_quality = {}
data_quality['HST'] = {
    'pixel_scales': 0.05,
    'psf_fwhm': 0.09,
    'background_sky_level': 0.1,
    'image_size': 151,
    'pixel_factor': 1,
}
data_quality['Euclid'] = {
    'pixel_scales': 0.1,
    'psf_fwhm': 0.18,
    'background_sky_level': 0.1,
    'image_size': 75,
    'pixel_factor': 4 * np.power(10, 0.4 * (25.23 - 25.931))
}
data_quality['JWST'] = {
    'pixel_scales': 0.031,
    'psf_fwhm': 0.14, # F444W
    'background_sky_level': 0.1,
    'image_size': 250,
    'pixel_factor': (0.03 / 0.05) ** 2.0 * (25.0 / 4.5) * 0.7
}
data_quality['Tianlin'] = {
    'pixel_scales': 0.01,
    'psf_fwhm': 0.02,
    'background_sky_level': 0.1,
    'image_size': 500,
    'pixel_factor': 4
}

pixel_scales = data_quality[instrument]['pixel_scales']
background_sky_level = data_quality[instrument]['background_sky_level']
psf_fwhm = data_quality[instrument]['psf_fwhm']
grid_nnn = data_quality[instrument]['image_size']
pixel_factor = data_quality[instrument]['pixel_factor']

noise_seed = 666

data_to_save_place = "mock/"

if subhalo_mode is True:

    cosmology = Planck15()
    critical_surface_density = (                                                                     
        cosmology.critical_surface_density_between_redshifts_solar_mass_per_kpc2_from(               
            redshift_0=redshift_lens, redshift_1=redshift_source                                   
        )                                                                                            
    )                                                                                                
    kpc_per_arcsec = cosmology.kpc_per_arcsec_from(redshift=redshift_lens)
    mass_converter = critical_surface_density * kpc_per_arcsec**2.0 #Msun/arcsec^2

    data_to_save_folder = 'subhalo_' + mock_data_ID
else:
    data_to_save_folder = 'No_sub_' + mock_data_ID


if lens_light_mode == 'default': 
    dataset_path = data_to_save_place + data_to_save_folder + '/default/'
elif lens_light_mode == 'only_lens_light':
    dataset_path = data_to_save_place + data_to_save_folder + '/only_lens_light/'
else:
    dataset_path = data_to_save_place + data_to_save_folder + '/no_lens_light/'
    
'''
================ SIMULATION ================
'''

grid = al.Grid2D.uniform(
    shape_native=(grid_nnn, grid_nnn),
    pixel_scales=pixel_scales,
    over_sampling=al.OverSamplingIterate(
        fractional_accuracy=0.9999, sub_steps=[2, 4, 8, 16]
    )
)

psf = al.Kernel2D.from_gaussian(
    shape_native=(7, 7), sigma=psf_fwhm/np.sqrt(8*np.log(2)), pixel_scales=grid.pixel_scales
)

simulator = al.SimulatorImaging(
    exposure_time=exposure_time, psf=psf, background_sky_level=background_sky_level, add_poisson_noise=True, noise_seed=noise_seed
)
    

shear_g1 = -0.051
shear_g2 = 0.076
external_shear = al.mp.ExternalShear(gamma_1=shear_g1, gamma_2=shear_g2)
                                       
if subhalo_mode is True:

    subhalo_profiles = {}

    subhalo_mass = al.mp.NFWMCRScatterLudlowSph(                                                                     
        centre=(sub_c0, sub_c1),                                                                    
        mass_at_200=sub_m200,                                                                         
        redshift_object=redshift_lens,                                                                     
        redshift_source=redshift_source,
        scatter_sigma=sub_sigma,                                                                      
    )    
    subhalo_profiles['sub_total'] = subhalo_mass

mass_profiles = {}

mass_c0 = -0.0
mass_c1 = -0.0
mass_e0 = 0.0630
mass_e1 = -0.0099
mass_einstein_radius = 1.4040

mass_profiles['total_profile'] = al.mp.Isothermal(
    centre=(mass_c0, mass_c1),
    ell_comps=(mass_e0, mass_e1),
    einstein_radius=mass_einstein_radius,
)

star_profiles = {}

with open('lens_info.json', 'r') as f:
    lens_light_info = json.load(f)

qn = 7
count_mge = 0
for i in range(qn): #nubmer of basis
    if i < qn - 1:
        rn = 30
    elif i == qn - 1:
        rn = 10
    count = 0
    for j in range(rn): #number of components in each basis
        temp_basis = lens_light_info['basis_{}'.format(i)]
        temp_profile = temp_basis['profile_{}'.format(j)]
        temp_intensity = temp_profile['intensity']
        if temp_intensity != 0.0:
            star_profiles['mge_{}'.format(count_mge)] = al.lp.Gaussian(
                centre=(temp_basis['centre_0'], temp_basis['centre_1']),
                ell_comps=(temp_basis['ell_comps_0'], temp_basis['ell_comps_1']),
                sigma=temp_profile['sigma'],
                intensity=temp_profile['intensity'] * pixel_factor
                )
            count += 1
            count_mge += 1


if lens_light_mode == 'no_lens_light':
    if subhalo_mode is True:
        lens_galaxy = al.Galaxy(redshift=redshift_lens, shear=external_shear, **mass_profiles, **subhalo_profiles) #NOTE:no lens light here
    else:
        lens_galaxy = al.Galaxy(redshift=redshift_lens, shear=external_shear, **mass_profiles)
elif lens_light_mode == 'default':
    if subhalo_mode is True:
        lens_galaxy = al.Galaxy(redshift=redshift_lens, shear=external_shear, **star_profiles, **mass_profiles, **subhalo_profiles)
        lens_galaxy_macro = al.Galaxy(redshift=redshift_lens, shear=external_shear, **star_profiles)
    else:
        lens_galaxy = al.Galaxy(redshift=redshift_lens, shear=external_shear, **star_profiles, **mass_profiles)
elif lens_light_mode == 'only_lens_light':
        lens_galaxy = al.Galaxy(redshift=redshift_lens, shear=external_shear, **star_profiles, **mass_profiles)


source_galaxy = al.Galaxy(
    redshift=redshift_source,
    light=al.lp.Gaussian(
        centre=(-0.0530, 0.1731),
        ell_comps=(-0.0824, -0.2345),
        sigma=0.0769,
        intensity=pixel_factor
    )
)


"""
Use these galaxies to setup a tracer, which will generate the image for the simulated `Imaging` dataset.
"""

if lens_light_mode == 'only_lens_light':
    tracer = al.Tracer(
        galaxies=[lens_galaxy]
    )
else:
    tracer = al.Tracer(
        galaxies=[lens_galaxy, source_galaxy]
    )

print('Create mock imaging...')
mock_imaging = simulator.via_tracer_from(tracer=tracer, grid=grid)

mock_imaging.output_to_fits(
    data_path=path.join(dataset_path, "image_lens_light_scaled.fits"),
    psf_path=path.join(dataset_path, "psf.fits"),
    noise_map_path=path.join(dataset_path, "noise_map_scaled.fits"),
    overwrite=True,
)
print('mock imaging outputed.')

if lens_light_mode != 'no_lens_light':
    simulator_ideal = al.SimulatorImaging(
        exposure_time=exposure_time, psf=psf, background_sky_level=0, add_poisson_noise=False, noise_seed=noise_seed
    )
    print('Creating lens light subtracted image...')
    lens_light_imaging = simulator_ideal.via_tracer_from(tracer=al.Tracer(galaxies=[lens_galaxy]), grid=grid)
    blur_lens_light_image = lens_light_imaging.data.native
    lens_light_subtracted_image = mock_imaging.data.native - blur_lens_light_image
    fits.writeto(path.join(dataset_path, 'lens_light_subtracted_image.fits'), np.flipud(lens_light_subtracted_image), overwrite=True)
    print('lens light subtracted image outputed.')

mat_plot_2d = aplt.MatPlot2D(output=aplt.Output(path=dataset_path, format="png"))
tracer_plotter = aplt.TracerPlotter(tracer=tracer, grid=grid, mat_plot_2d=mat_plot_2d)
tracer_plotter.subplot_tracer()

imaging_plotter = aplt.ImagingPlotter(dataset=mock_imaging, mat_plot_2d=mat_plot_2d)
imaging_plotter.subplot_dataset()

input_para = {                                                                              
    'redshift_lens': redshift_lens,
    'redshift_source': redshift_source,
    'exposure_time': exposure_time,
    'background_sky_level': background_sky_level,
    'noise_seed': noise_seed,
    'SIE_centre': (mass_c0, mass_c1),
    'SIE_ell_comps': (mass_e0, mass_e1),
    'SIE_einstein_radius': mass_einstein_radius,
    'shear_g1': shear_g1,
    'shear_g2': shear_g2
}                                                                                            

if subhalo_mode is True:                                                                            
    input_para['subhalo_mode'] = 1
    input_para['sub_c0'] = sub_c0
    input_para['sub_c1'] = sub_c1
    input_para['sub_m200'] = sub_m200
    input_para['sub_scatter_sigma'] = sub_sigma
                                                                                                
with open(path.join(dataset_path, 'input_para.json'), 'w') as f:                                           
    json.dump(input_para, f)     

max_edge = np.max(grid)

fig, axes = plt.subplots(1, 1, figsize=(14.5, 13.33))
ax = axes.imshow(mock_imaging.data.native, cmap='jet', extent=[-max_edge, max_edge, -max_edge, max_edge], vmin=0.0, vmax=0.7)
from mpl_toolkits.axes_grid1 import make_axes_locatable, axes_size
divider = make_axes_locatable(axes)
width = axes_size.AxesY(axes, aspect=0.05)
pad = axes_size.Fraction(0.5, width)
cax = divider.append_axes("right", size=width, pad=pad)
colorbar = plt.colorbar(ax, cax=cax)
colorbar.ax.tick_params(labelsize=23)
colorbar.set_label(r'$e^-/s$', fontsize=40)
axes.scatter(sub_c1, sub_c0, marker='x', c='r', s=400, linewidths=5)
axes.set_xlabel(r'$x\ {\rm [arcsec]}$', fontsize=40)
axes.set_ylabel(r'$y\ {\rm [arcsec]}$', fontsize=40)
axes.tick_params(length=4, width=1.2, which='major',
                top=False,right=False, labelsize=5,direction='in')
axes.tick_params(length=2, width=1.2, which='minor',
                top=False,right=False, labelsize=5,direction='in')
axes.set_xlim(-2.5, 2.5)
axes.set_ylim(-2.5, 2.5)
# plt.plot(pos[:, 1], pos[:, 0], '+')
plt.tight_layout()
plt.savefig(path.join(dataset_path, 'propose_subhalo_positions.pdf'))

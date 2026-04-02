#%%
import autofit as af
import autolens as al
from os import path
import numpy as np
import sys
sys.path.insert(0, '/home/wkh/autolens_github/autolens_workspace')
import slam

# *******
config_path = '/home/wkh/autolens_github/autolens_workspace/config'
output_path = '/home/wkh/strong_lensing/outputs'
# *******
# lens_light_mode = 'only_lens_light'
lens_light_mode = 'default'
# lens_light_mode = 'no_lens_light'
instrument = 'Tianlin'
dataset_name = f'subhalo_{instrument}_parametric_1e7_snr250'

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
intensity_factor = data_quality[instrument]['pixel_factor']
pixel_scales = data_quality[instrument]['pixel_scales']


"""
__Configs__
"""
from autoconf import conf

conf.instance.push(new_path=config_path, output_path=output_path)

dataset_path = f'/home/wkh/Tianlin_test/mock/{dataset_name}/default'

dataset = al.Imaging.from_fits(
    data_path=path.join(dataset_path, "lens_light_subtracted_image.fits"),
    noise_map_path=path.join(dataset_path, "noise_map_scaled.fits"),
    psf_path=path.join(dataset_path, "psf.fits"),
    pixel_scales=pixel_scales,
)

mask_radius = 2.5
mask = al.Mask2D.circular(
    shape_native=dataset.shape_native,
    pixel_scales=pixel_scales,
    centre=(-0.0, 0.0),
    radius=mask_radius,
)

dataset = dataset.apply_mask(mask=mask)

settings_search = af.SettingsSearch(
    path_prefix='Tianlin_mock',
    unique_tag=dataset_name,
    number_of_cores=int(sys.argv[1]),
    session=None,
)

# ===================================================
# macro model
analysis_1 = al.AnalysisImaging(dataset=dataset)

source_lp_result = slam.source_lp.run(
    settings_search = settings_search,
    analysis = analysis_1,
    lens_bulge = None,
    lens_disk = None,
    source_bulge = af.Model(al.lp_linear.Gaussian),
    mass = af.Model(
        al.mp.Isothermal,
    ),
    redshift_lens = 0.222,
    redshift_source = 0.609
)

# ===================================================
# subhalo modeling
redshift_lens = 0.222
redshift_source = 0.609

mass = al.util.chaining.mass_from(
    mass=af.Model(al.mp.Isothermal),
    mass_result=source_lp_result.model.galaxies.lens.mass,
    unfix_mass_centre=True,
)
shear = source_lp_result.model.galaxies.lens.shear
bulge = source_lp_result.instance.galaxies.lens.bulge
source = source_lp_result.model.galaxies.source

subhalo_y = -0.45
subhalo_x = -1.13
subhalo_mass = af.Model(al.mp.NFWMCRScatterLudlowSph)
subhalo = af.Model(al.Galaxy, mass=subhalo_mass)
subhalo.redshift = redshift_lens
subhalo.mass.centre_0 = af.GaussianPrior(mean=subhalo_y, sigma=0.5)
subhalo.mass.centre_1 = af.GaussianPrior(mean=subhalo_x, sigma=0.5)
subhalo.mass.mass_at_200 = af.LogUniformPrior(lower_limit=1e6, upper_limit=1e10)
subhalo.mass.scatter_sigma = af.GaussianPrior(mean=0.0, sigma=3.0)
subhalo.mass.redshift_object = redshift_lens
subhalo.mass.redshift_source = redshift_source

model_final = af.Collection(
    galaxies=af.Collection(
        lens=af.Model(
            al.Galaxy,
            redshift=redshift_lens,
            mass=mass,
            shear=shear,
            bulge=bulge,
            disk=None
        ),
        subhalo=subhalo,
        source=source,
    )
)

search = af.Nautilus(
    name=f'subhalo[1]',
    **settings_search.search_dict,
    n_live=2000,
)

result_4 = search.fit(model=model_final, analysis=analysis_1, **settings_search.fit_dict)
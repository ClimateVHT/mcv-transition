import glob
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import cartopy
import cartopy.crs as ccrs
import cmocean
import numpy as np
import xarray as xr

import rioxarray
import rasterio
import datacube
from datacube.utils.cog import write_cog


variables_dict = {
    'apple-chill-accumulation': ('apple-chill-accumulation', 'apple-chill-accumulation'),
    'cherry-fruit-cracking-days': ('cherry-fruit-cracking-days-at-maturity', 'days'),
    'cotton-day-degrees': ('cotton-day-degrees', 'cotton-day-degrees'),
    'general-average-summer-temperature': ('tavg', 'tavg'),
    'general-average-winter-temperature': ('tavg', 'tavg'),
    'general-drought-intensity': ('drought_intensity', 'drought_intensity'),
    'general-hot-days': ('general-hot-days', 'days'),
    'general-summer-eto': ('general-summer-eto', 'eto'),
    'general-time-in-drought': ('time_in_drought', 'time_in_drought'),
    'general-time-in-hot-dry-events': ('time_in_hot_dry_events', 'time_hot_dry_events'),
    'mango-wet-days-at-harvest': ('mango-wet-days-at-harvest', 'days'),
    'northern-beef-dry-season-rainfall': ('agcd-precip', 'agcd-precip'),
    'northern-beef-wet-season-rainfall': ('agcd-precip', 'agcd-precip'),
    'potato-frost-days-at-tuber-initiation': ('potato-frost-days-at-tuber-initiation', 'days'),
    'sheep-cold-exposure': ('sheep-cold-exposure', 'cold-exposure'),
    'southern-beef-heat-stress-days': ('southern-beef-heat-stress-days', 'southern-beef-heat-stress-days-agcd'),
    'winegrape-heatwaves': ('winegrape-heatwaves', 'heatwaves'),
}
# Stll to come:
#  cold days for flower induction - Mango
#  heatwaves - Beef (northern)
#  hot days during flowering - Avocado

# Not relevant:
#  general-hot-dry-events-baseline-thresholds
#  general-drought-baseline-thresholds
#  general-historical-drought-events 
#  general-historical-hot-dry-events

cmip6_to_cmip5_experiment = {}
cmip6_to_cmip5_experiment['ssp245'] = 'rcp45'
cmip6_to_cmip5_experiment['ssp370'] = 'rcp85'


# Difference in "Change by 2050s" category

def add_diff_attrs(da, variable):
    """Add metadata attributes to the difference in change category data"""

    da = da.copy()
    da = da.isel(lat=slice(None, None, -1))
    da['lat'].attrs['long_name'] = 'latitude'
    da['lat'].attrs['units'] = 'degrees_north'
    da['lon'].attrs['long_name'] = 'longitude'
    da['lon'].attrs['units'] = 'degrees_east'
    da.attrs['standard_name'] = 'difference_in_change_category'
    da.attrs['long_name'] = 'difference in change by 2050s category from CMIP5 (rcp45) to CMIP6 (ssp245)'
    da.attrs['categories'] = '0 = Unchanged Increase; 1 = Increase to Minimal; 2 = Increase to Decrease; 3 = Minimal to Increase; 4 = Unchanged Minimal; 5 = Minimal to Decrease; 6 = Decrease to Increase; 7 = Decrease to Minimal; 8 = Unchanged Decrease'
    da.attrs['variable'] = variable
    da.rio.write_crs("EPSG:4326", inplace=True)

    return da


def change_cat_comparison(cmip5_cat, cmip6_cat):
    """Compare change category between CMIP5 and CMIP6.

    Input categories: 0=minimal, 1=increase, 2=decrease
    Output categories:
       0  Unchanged: Increase
       1  Change: Increase to Minimal
       2  Change: Increase to Decrease
       3  Change: Minimal to Increase
       4  Unchanged: Minimal
       5  Change: Minimal to Decrease
       6  Change: Decrease to Increase
       7  Change: Decrease to Minimal
       8  Unchanged: Decrease

    """

    change_mapping = {
        (1, 1): 0,
        (1, 0): 1,
        (1, 2): 2,
        (0, 1): 3,
        (0, 0): 4,
        (0, 2): 5,
        (2, 1): 6,
        (2, 0): 7,
        (2, 2): 8,
    }
    
    if (cmip5_cat in [0, 1, 2]) and (cmip6_cat in [0, 1, 2]):
        output = change_mapping[(cmip5_cat, cmip6_cat)]
    else:
        output = np.float32(np.nan)
        
    return output 


def plot_change_cat(variable, write_cog_file=False):
    """Plot the change category."""
    
    data_dir = '/Volumes/{d61-csa-p2}/work/CSA/Science/Data/cmip6-transition-data'
    cmip5_file = glob.glob(f'{data_dir}/{variable}/netcdf/{variable}*cmip5-change-cat.nc')[0]
    cmip6_file = glob.glob(f'{data_dir}/{variable}/netcdf/{variable}*cmip6-change-cat.nc')[0]
    cmip5_da = xr.open_dataset(cmip5_file, decode_times=False)['change-cat']
    cmip6_da = xr.open_dataset(cmip6_file, decode_times=False)['change-cat']

    diff_cat = xr.apply_ufunc(change_cat_comparison, cmip5_da, cmip6_da, vectorize=True)
    cmip6_cat = xr.where(cmip6_da == 2, -1, cmip6_da)
    cmip5_cat = xr.where(cmip5_da == 2, -1, cmip5_da)
    
    if write_cog_file:
        diff_cat = add_diff_attrs(diff_cat, variable)
        outfile = cmip5_file.split('/')[-1].replace('cmip5-change-cat', 'cmip5-to-cmip6-change-cat')
        outfile = outfile.replace('.nc', '.tif')
        outpath = f'data/change-cat/{outfile}'
        write_cog(geo_im=diff_cat, fname=outpath, overwrite=True)
        print(outpath)
    
    fig = plt.figure(figsize=[10, 5])
    cbar_pad = 0.04
    
    ax1 = fig.add_subplot(131, projection=ccrs.PlateCarree())
    cmip5_obj = cmip5_cat.plot(
        ax=ax1,
        transform=ccrs.PlateCarree(),
        levels=[-1.5, -0.5, 0.5, 1.5],
        cbar_kwargs={'location': 'bottom', 'pad': cbar_pad, 'label': None},
    )
    ax1.set_title('CMIP5')
    cmip5_cbar = cmip5_obj.colorbar
    cmip5_cbar.set_ticks([-1, 0, 1], labels=['decrease', 'minimal', 'increase'])
    
    ax2 = fig.add_subplot(132, projection=ccrs.PlateCarree())
    cmip6_obj = cmip6_cat.plot(
        ax=ax2,
        transform=ccrs.PlateCarree(),
        levels=[-1.5, -0.5, 0.5, 1.5],
        cbar_kwargs={'location': 'bottom', 'pad': cbar_pad, 'label': None},
    )
    ax2.set_title('CMIP6')
    cmip6_cbar = cmip6_obj.colorbar
    cmip6_cbar.set_ticks([-1, 0, 1], labels=['decrease', 'minimal', 'increase'])

    diff_colors = ['#8CD17D', '#FFBE7D', '#F28E2B', '#59A14F', '#8CD17D', '#59A14F', '#F28E2B', '#FFBE7D', '#8CD17D']
    ax3 = fig.add_subplot(133, projection=ccrs.PlateCarree())
    diff_obj = diff_cat.plot(
        ax=ax3,
        transform=ccrs.PlateCarree(),
        levels=[-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5],
        colors=diff_colors,
        cbar_kwargs={'location': 'bottom', 'pad': cbar_pad, 'label': None},
    )
    ax3.set_title('Comparison')
    diff_cbar = diff_obj.colorbar
    diff_cbar.set_ticks([0, 1, 2, 3, 4, 5, 6, 7, 8])

    for ax in [ax1, ax2, ax3]:
        ax.coastlines()
        ax.add_feature(cartopy.feature.STATES)
    
    plt.suptitle(variable, y=0.85)
    plt.tight_layout()
    plt.show()


# Difference in "2050s Average" value

def get_transition_data(variable, cmip6_exp, change=False):
    """Get transition data"""

    future_var, base_var = variables_dict[variable]
    cmip5_exp = cmip6_to_cmip5_experiment[cmip6_exp]

    cmip6_data = {}
    cmip5_data = {}
    data_dir = '/Volumes/{d61-csa-p2}/work/CSA/Science/Data/cmip6-transition-data/'
    if variable in ['general-drought-intensity', 'general-time-in-drought', 'general-time-in-hot-dry-events']:
        cmip6_base_file = glob.glob(f'{data_dir}/{variable}/netcdf/{variable}*1996-2025-with-cmip6-baseline-1985-2014.nc')[0]
        cmip5_base_file = glob.glob(f'{data_dir}/{variable}/netcdf/{variable}*1996-2025-with-cmip5-baseline-1986-2005.nc')[0]
        cmip6_data['base'] = xr.open_dataset(cmip6_base_file, decode_times=False)[base_var]
        cmip5_data['base'] = xr.open_dataset(cmip5_base_file, decode_times=False)[base_var]
    else:
        base_file = glob.glob(f'{data_dir}/{variable}/netcdf/{variable}*1996-2025-avg.nc')[0]
        cmip6_data['base'] = xr.open_dataset(base_file, decode_times=False)[base_var]
        cmip5_data['base'] = cmip6_data['base']
    cmip6_mid_file = glob.glob(f'{data_dir}/{variable}/netcdf/{variable}*cmip6-2035-2064-{cmip6_exp}*mmm-avg.nc')[0]
    cmip5_mid_file = glob.glob(f'{data_dir}/{variable}/netcdf/{variable}*cmip5-2036-2065-{cmip5_exp}*mmm-avg.nc')[0]
    cmip6_late_file = glob.glob(f'{data_dir}/{variable}/netcdf/{variable}*cmip6-2070-2099-{cmip6_exp}*mmm-avg.nc')[0]
    cmip5_late_file = glob.glob(f'{data_dir}/{variable}/netcdf/{variable}*cmip5-2056-2085-{cmip5_exp}*mmm-avg.nc')[0]

    cmip6_future_var = future_var
    if variable in ['northern-beef-dry-season-rainfall', 'northern-beef-wet-season-rainfall']:
        cmip5_future_var = 'precip'
    else:
        cmip5_future_var = future_var
    cmip6_data['mid'] = xr.open_dataset(cmip6_mid_file, decode_times=False)[cmip6_future_var]
    cmip5_data['mid'] = xr.open_dataset(cmip5_mid_file, decode_times=False)[cmip5_future_var]
    cmip6_data['late'] = xr.open_dataset(cmip6_late_file, decode_times=False)[cmip6_future_var]
    cmip5_data['late'] = xr.open_dataset(cmip5_late_file, decode_times=False)[cmip5_future_var]

    if change:
        mid_label = 'cmip6-2035-2064-change-minus-cmip5-2036-2065-change'
        late_label = 'cmip6-2070-2099-change-minus-cmip5-2056-2085-change'
    else:
        mid_label = 'cmip6-2035-2064-ave-minus-cmip5-2036-2065-ave'
        late_label = 'cmip6-2070-2099-ave-minus-cmip5-2056-2085-ave'
    outfile_names = {}
    outfile_names['mid'] = cmip5_mid_file.split('/')[-1].replace('cmip5-2036-2065', mid_label).replace(cmip5_exp, f'{cmip6_exp}-{cmip5_exp}').replace('.nc', '.tif')
    outfile_names['late'] = cmip5_late_file.split('/')[-1].replace('cmip5-2056-2085', late_label).replace(cmip5_exp, f'{cmip6_exp}-{cmip5_exp}').replace('.nc', '.tif')
    
    return cmip6_data, cmip5_data, outfile_names


def add_comparison_attrs(da, variable, cmip6_exp, cmip5_exp, time_period, change=False):
    """Add metadata attributes to raw comparison data"""

    cmip6_details_dict = {
        'mid': f'{cmip6_exp}, 2035-2064',
        'late': f'{cmip6_exp}, 2070-2099',
    }
    cmip5_details_dict = {
        'mid': f'{cmip5_exp}, 2036-2065',
        'late': f'{cmip5_exp}, 2056-2085',
    }
    
    da = da.copy()
    da = da.isel(lat=slice(None, None, -1))
    da['lat'].attrs['long_name'] = 'latitude'
    da['lat'].attrs['units'] = 'degrees_north'
    da['lon'].attrs['long_name'] = 'longitude'
    da['lon'].attrs['units'] = 'degrees_east'
    da.attrs['standard_name'] = variable
    long_var = variable.replace('-', ' ')
    quantity = 'change' if change else 'average value'
    cmip5_details = cmip5_details_dict[time_period]
    cmip6_details = cmip6_details_dict[time_period]
    da.attrs['long_name'] = f'difference in {long_var} {quantity} between CMIP6 ({cmip6_details}) and CMIP5 ({cmip5_details})'
    da.rio.write_crs("EPSG:4326", inplace=True)

    return da


def plot_raw_comparison(variable, cmip6_exp, var_levels, diff_levels, cmap, extend='neither', write_cog_file=False):
    """Plot comparison between CMIP6 and CMIP5"""

    cmip6_data, cmip5_data, outfile_names = get_transition_data(variable, cmip6_exp, change=False)
    cmip5_exp = cmip6_to_cmip5_experiment[cmip6_exp]
    
    diff_mid_da = cmip6_data['mid'] - cmip5_data['mid']
    diff_late_da = cmip6_data['late'] - cmip5_data['late']

    if write_cog_file:
        diff_mid_da = add_comparison_attrs(diff_mid_da, variable, cmip6_exp, cmip5_exp, 'mid', change=False)
        outpath_mid = f'data/ave-value/{outfile_names['mid']}'
        write_cog(geo_im=diff_mid_da, fname=outpath_mid, overwrite=True)
        print(outpath_mid)

        diff_late_da = add_comparison_attrs(diff_late_da, variable, cmip6_exp, cmip5_exp, 'late', change=False)
        outpath_late = f'data/ave-value/{outfile_names['late']}'
        write_cog(geo_im=diff_late_da, fname=outpath_late, overwrite=True)
        print(outpath_late)

    fig = plt.figure(figsize=[10, 10])
    
    units = cmip6_data['mid'].attrs['units']
    cbar_pad = 0.04
    
    ax1 = fig.add_subplot(231, projection=ccrs.PlateCarree())
    cmip5_data['mid'].plot(
        ax=ax1,
        transform=ccrs.PlateCarree(),
        levels=var_levels,
        extend=extend,
        cmap=cmap,
        cbar_kwargs={'label': units, 'location': 'bottom', 'pad': cbar_pad},
    )
    ax1.set_title(f'CMIP5 (2036-2065, {cmip5_exp})')
    
    ax2 = fig.add_subplot(232, projection=ccrs.PlateCarree())
    cmip6_data['mid'].plot(
        ax=ax2,
        transform=ccrs.PlateCarree(),
        levels=var_levels,
        extend=extend,
        cmap=cmap,
        cbar_kwargs={'label': units, 'location': 'bottom', 'pad': cbar_pad},
    )
    ax2.set_title(f'CMIP6 (2035-2064, {cmip6_exp})')
    
    ax3 = fig.add_subplot(233, projection=ccrs.PlateCarree())
    diff_mid_da.plot(
        ax=ax3,
        transform=ccrs.PlateCarree(),
        levels=diff_levels,
        extend='both',
        cmap='RdBu_r',
        cbar_kwargs={'label': f'difference ({units})', 'location': 'bottom', 'pad': cbar_pad},
    )
    ax3.set_title('Difference (CMIP6 - CMIP5)')

    ax4 = fig.add_subplot(234, projection=ccrs.PlateCarree())
    cmip5_data['late'].plot(
        ax=ax4,
        transform=ccrs.PlateCarree(),
        levels=var_levels,
        extend=extend,
        cmap=cmap,
        cbar_kwargs={'label': units, 'location': 'bottom', 'pad': cbar_pad},
    )
    ax4.set_title(f'CMIP5 (2056-2085, {cmip5_exp})')
    
    ax5 = fig.add_subplot(235, projection=ccrs.PlateCarree())
    cmip6_data['late'].plot(
        ax=ax5,
        transform=ccrs.PlateCarree(),
        levels=var_levels,
        extend=extend,
        cmap=cmap,
        cbar_kwargs={'label': units, 'location': 'bottom', 'pad': cbar_pad},
    )
    ax5.set_title(f'CMIP6 (2070-2099, {cmip6_exp})')
    
    ax6 = fig.add_subplot(236, projection=ccrs.PlateCarree())
    diff_late_da.plot(
        ax=ax6,
        transform=ccrs.PlateCarree(),
        levels=diff_levels,
        extend='both',
        cmap='RdBu_r',
        cbar_kwargs={'label': f'difference ({units})', 'location': 'bottom', 'pad': cbar_pad},
    )
    ax6.set_title('Difference (CMIP6 - CMIP5)')
    
    for ax in [ax1, ax2, ax3, ax4, ax5, ax6]:
        ax.coastlines()
        ax.add_feature(cartopy.feature.STATES)
    #    gls = ax.gridlines(linestyle="--", draw_labels=True)
    #    gls.top_labels = False
    #    gls.right_labels = False
    #    ax.tick_params(axis='y', labelleft=False)

    fig.subplots_adjust(hspace=0) 
    plt.suptitle(f'{variable} (multi-model mean)', y=0.85)
    plt.tight_layout()
    plt.show()

# Difference in "Change by 2050s" value

def plot_change_comparison(variable, cmip6_exp, var_levels, diff_levels, cmap, extend='neither', write_cog_file=False):
    """Plot comparison between CMIP6 and CMIP5"""

    cmip6_data, cmip5_data, outfile_names = get_transition_data(variable, cmip6_exp, change=True)
    cmip5_exp = cmip6_to_cmip5_experiment[cmip6_exp]
    
    cmip6_mid_change_da = cmip6_data['mid'] - cmip6_data['base']
    cmip5_mid_change_da = cmip5_data['mid'] - cmip5_data['base']
    cmip6_late_change_da = cmip6_data['late'] - cmip6_data['base']
    cmip5_late_change_da = cmip5_data['late'] - cmip5_data['base']
    diff_mid_change_da = cmip6_mid_change_da - cmip5_mid_change_da
    diff_late_change_da = cmip6_late_change_da - cmip5_late_change_da

    if write_cog_file:
        diff_mid_change_da = add_comparison_attrs(diff_mid_change_da, variable, cmip6_exp, cmip5_exp, 'mid', change=True)
        outpath_mid = f'data/change-value/{outfile_names['mid']}'
        write_cog(geo_im=diff_mid_change_da, fname=outpath_mid, overwrite=True)
        print(outpath_mid)

        diff_late_change_da = add_comparison_attrs(diff_late_change_da, variable, cmip6_exp, cmip5_exp, 'late', change=True)
        outpath_late = f'data/change-value/{outfile_names['late']}'
        write_cog(geo_im=diff_late_change_da, fname=outpath_late, overwrite=True)
        print(outpath_late)
    
    fig = plt.figure(figsize=[10, 10])
    
    units = cmip6_data['mid'].attrs['units']
    cbar_pad = 0.04
    
    ax1 = fig.add_subplot(231, projection=ccrs.PlateCarree())
    cmip5_mid_change_da.plot(
        ax=ax1,
        transform=ccrs.PlateCarree(),
        levels=var_levels,
        extend=extend,
        cmap=cmap,
        cbar_kwargs={'label': f'projected change ({units})', 'location': 'bottom', 'pad': cbar_pad},
    )
    ax1.set_title(f'CMIP5 (2036-2065, {cmip5_exp})')
    
    ax2 = fig.add_subplot(232, projection=ccrs.PlateCarree())
    cmip6_mid_change_da.plot(
        ax=ax2,
        transform=ccrs.PlateCarree(),
        levels=var_levels,
        extend=extend,
        cmap=cmap,
        cbar_kwargs={'label': f'projected change ({units})', 'location': 'bottom', 'pad': cbar_pad},
    )
    ax2.set_title(f'CMIP6 (2035-2064, {cmip6_exp})')
    
    ax3 = fig.add_subplot(233, projection=ccrs.PlateCarree())
    diff_mid_change_da.plot(
        ax=ax3,
        transform=ccrs.PlateCarree(),
        levels=diff_levels,
        extend='both',
        cmap='RdBu_r',
        cbar_kwargs={'label': f'difference ({units})', 'location': 'bottom', 'pad': cbar_pad},
    )
    ax3.set_title('Difference (CMIP6 - CMIP5)')

    ax4 = fig.add_subplot(234, projection=ccrs.PlateCarree())
    cmip5_late_change_da.plot(
        ax=ax4,
        transform=ccrs.PlateCarree(),
        levels=var_levels,
        extend=extend,
        cmap=cmap,
        cbar_kwargs={'label': f'projected change ({units})', 'location': 'bottom', 'pad': cbar_pad},
    )
    ax4.set_title(f'CMIP5 (2056-2085, {cmip5_exp})')
    
    ax5 = fig.add_subplot(235, projection=ccrs.PlateCarree())
    cmip6_late_change_da.plot(
        ax=ax5,
        transform=ccrs.PlateCarree(),
        levels=var_levels,
        extend=extend,
        cmap=cmap,
        cbar_kwargs={'label': f'projected change ({units})', 'location': 'bottom', 'pad': cbar_pad},
    )
    ax5.set_title(f'CMIP6 (2070-2099, {cmip6_exp})')
    
    ax6 = fig.add_subplot(236, projection=ccrs.PlateCarree())
    diff_late_change_da.plot(
        ax=ax6,
        transform=ccrs.PlateCarree(),
        levels=diff_levels,
        extend='both',
        cmap='RdBu_r',
        cbar_kwargs={'label': f'difference ({units})', 'location': 'bottom', 'pad': cbar_pad},
    )
    ax6.set_title('Difference (CMIP6 - CMIP5)')
    
    for ax in [ax1, ax2, ax3, ax4, ax5, ax6]:
        ax.coastlines()
        ax.add_feature(cartopy.feature.STATES)
    #    gls = ax.gridlines(linestyle="--", draw_labels=True)
    #    gls.top_labels = False
    #    gls.right_labels = False
    #    ax.tick_params(axis='y', labelleft=False)

    fig.subplots_adjust(hspace=0) 
    plt.suptitle(f'{variable} (multi-model mean)', y=0.85)
    plt.tight_layout()
    plt.show()

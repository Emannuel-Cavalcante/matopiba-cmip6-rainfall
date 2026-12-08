import os
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import regionmask
from scipy.stats import pearsonr, t
from scipy import stats

warnings.filterwarnings("ignore")

# ==============================================================================
# 0. GENERAL PATHS AND REPOSITORY CONFIGURATION
# ==============================================================================
# Replace these relative paths with the local locations of your datasets
BASE_DATA_DIR = Path("./data")
DIR_CMIP6_SCREENING = BASE_DATA_DIR / "cmip6_precipitation_coarse"
DIR_PRECIP_HIGHRES = BASE_DATA_DIR / "precipitation_1p25deg"
DIR_DYNAMICS = BASE_DATA_DIR / "atmospheric_dynamics"
SHP_MATOPIBA = BASE_DATA_DIR / "shapefiles" / "Matopiba_Perimetro.shp"
OBSERVED_FILE_COARSE = "REFERENCIA_OBSERVADA_MATOPIBA_1979_2020_COARSE.nc"
ERA5_PRECIP_FILE = DIR_PRECIP_HIGHRES / "ERA5_TOTAL_AREA.nc"
ERA5_DYN_FILE = DIR_DYNAMICS / "ERA5_SouthAmerica_Dynamics_1979_2014.nc"
OUT_DIR = Path("./results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_SUBSET = ['FIO_ESM_2_0', 'TAIESM1', 'CMCC_CM2_SR5']

GDF_MATOPIBA = gpd.read_file(SHP_MATOPIBA)

print("=" * 100)
print("CMIP6 HYDROCLIMATIC AND DYNAMIC EVALUATION PIPELINE OVER MATOPIBA (1979–2014)")
print("=" * 100)

# ==============================================================================
# SECTION 1: TIER 1 SCREENING ON COARSEST COMMON GRID (~2.80°, 26 MODELS + MME + ENSMEAN)
# ==============================================================================
print("\n" + "#" * 100)
print("SECTION 1: TIER 1 SCREENING (~2.80° COARSEST GRID, 26 CMIP6 MODELS, MME, AND ENSMEAN)")
print("#" * 100)

nc_files_tier1 = sorted([
    f for f in os.listdir(DIR_CMIP6_SCREENING)
    if f.endswith('1979_2014.nc') and 'REFERENCIA' not in f and 'DINAMICA' not in f.upper()
])
model_configs_t1 = {fname.split('_MATOPIBA')[0].upper(): {"file": fname} for fname in nc_files_tier1}

seasons_en = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}
season_labels = {
    "DJF": "Summer (DJF)",
    "MAM": "Autumn (MAM)",
    "JJA": "Winter (JJA)",
    "SON": "Spring (SON)"
}

def get_coarsest_grid_t1(files_paths):
    max_res = 0
    target_ds = None
    print("Analyzing spatial resolutions to identify the coarsest common grid...")
    for f in files_paths:
        with xr.open_dataset(f) as temp_ds:
            lat_name = next(k for k in ['lat', 'latitude', 'nav_lat', 'LAT'] if k in temp_ds.coords)
            lon_name = next(k for k in ['lon', 'longitude', 'nav_lon', 'LON'] if k in temp_ds.coords)
            res = (np.diff(temp_ds[lat_name]).mean() + np.diff(temp_ds[lon_name]).mean()) / 2
            if abs(res) > max_res:
                max_res = abs(res)
                target_ds = temp_ds.copy().load()
    print(f"Target screening grid identified: ~{max_res:.2f}° spatial resolution")
    return target_ds

def load_and_mask_t1(filepath, gdf, target_grid):
    try:
        ds = xr.open_dataset(filepath)
        if not np.issubdtype(ds.time.dtype, np.datetime64):
            ds['time'] = ds.indexes['time'].to_datetimeindex()
        
        ren_dict = {k: 'lat' for k in ['latitude', 'nav_lat', 'LAT'] if k in ds.coords}
        ren_dict.update({k: 'lon' for k in ['longitude', 'nav_lon', 'LON'] if k in ds.coords})
        if ren_dict:
            ds = ds.rename(ren_dict)
        
        if ds.lon.max() > 180:
            ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180)).sortby('lon')
        ds = ds.sortby('lat')

        ds = ds.sel(time=slice("1979-01-01", "2014-12-31"))
        ds = ds.interp(lat=target_grid.lat, lon=target_grid.lon, method='linear')
        
        mask = regionmask.mask_3D_geopandas(gdf, ds.lon, ds.lat)
        weights = np.cos(np.deg2rad(ds.lat))
        
        v_name = next(var for var in ['pr', 'precip', 'tp'] if var in ds.data_vars)
        da_masked = ds[v_name].where(mask.isel(region=0))
        ts_weighted = da_masked.weighted(weights).mean(dim=['lat', 'lon'])
        
        df = ts_weighted.to_dataframe().reset_index()
        df['time'] = pd.to_datetime([f"{d.year:04d}-{d.month:02d}-01" for d in df['time']])
        df = df.set_index('time')
        df['month'] = df.index.month
        
        if df[v_name].max() < 0.1:
            df[v_name] = df[v_name] * 86400.0 * df.index.days_in_month
            
        return df[['month', v_name]].rename(columns={v_name: 'precip'})
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return None

all_files_t1 = [DIR_CMIP6_SCREENING / OBSERVED_FILE_COARSE] + [
    DIR_CMIP6_SCREENING / cfg['file'] for cfg in model_configs_t1.values()
]
coarsest_ref = get_coarsest_grid_t1(all_files_t1)

ren_ref = {k: 'lat' for k in ['latitude', 'nav_lat', 'LAT'] if k in coarsest_ref.coords}
ren_ref.update({k: 'lon' for k in ['longitude', 'nav_lon', 'LON'] if k in coarsest_ref.coords})
if ren_ref:
    coarsest_ref = coarsest_ref.rename(ren_ref)
if coarsest_ref.lon.max() > 180:
    coarsest_ref = coarsest_ref.assign_coords(lon=(((coarsest_ref.lon + 180) % 360) - 180)).sortby('lon')
coarsest_ref = coarsest_ref.sortby('lat')

obs_df_t1 = load_and_mask_t1(DIR_CMIP6_SCREENING / OBSERVED_FILE_COARSE, GDF_MATOPIBA, coarsest_ref)

models_data_t1 = {}
for name, cfg in model_configs_t1.items():
    df_m = load_and_mask_t1(DIR_CMIP6_SCREENING / cfg['file'], GDF_MATOPIBA, coarsest_ref)
    if df_m is not None:
        models_data_t1[name] = df_m.reindex(obs_df_t1.index)

# --- 1A: Composite Skill Score (Eq. 1) ---
def minmax_norm_11(series):
    denom = series.max() - series.min()
    return (series - series.min()) / denom if denom != 0 else pd.Series(0.0, index=series.index)

records_11 = []
for m_name, m_df in models_data_t1.items():
    row = {'Model': m_name.replace('_', '-')}
    for s_name, s_months in seasons_en.items():
        obs_s = obs_df_t1[obs_df_t1['month'].isin(s_months)]['precip'].dropna()
        mod_s = m_df[m_df['month'].isin(s_months)]['precip'].dropna()
        comb = pd.concat([obs_s, mod_s], axis=1).dropna()
        y_t, y_p = comb.iloc[:, 0], comb.iloc[:, 1]
        
        row[f'{s_name}_r'] = np.corrcoef(y_t, y_p)[0, 1]
        row[f'{s_name}_abs_bias'] = abs(y_p.mean() - y_t.mean())
        row[f'{s_name}_rmse'] = np.sqrt(np.mean((y_p - y_t) ** 2))
        
    comb_all = pd.concat([obs_df_t1['precip'], m_df['precip']], axis=1).dropna()
    yt_all, yp_all = comb_all.iloc[:, 0], comb_all.iloc[:, 1]
    row['ALL_r'] = np.corrcoef(yt_all, yp_all)[0, 1]
    row['ALL_abs_bias'] = abs(yp_all.mean() - yt_all.mean())
    row['ALL_rmse'] = np.sqrt(np.mean((yp_all - yt_all) ** 2))
    records_11.append(row)

df_metrics_11 = pd.DataFrame(records_11).set_index('Model')
df_scores_11 = pd.DataFrame(index=df_metrics_11.index)
for period in ['DJF', 'MAM', 'JJA', 'SON', 'ALL']:
    norm_r = minmax_norm_11(df_metrics_11[f'{period}_r'])
    norm_bias_rev = minmax_norm_11(-df_metrics_11[f'{period}_abs_bias'])
    norm_rmse_rev = minmax_norm_11(-df_metrics_11[f'{period}_rmse'])
    df_scores_11[period] = ((norm_r + norm_bias_rev + norm_rmse_rev) / 3.0) * 4.0

df_scores_11['Trans_Mean'] = df_scores_11[['MAM', 'SON']].mean(axis=1)
df_scores_11['Seasonal_Mean'] = df_scores_11[['DJF', 'MAM', 'JJA', 'SON']].mean(axis=1)
df_scores_11 = df_scores_11.sort_values(by='Seasonal_Mean', ascending=False)
df_scores_11['Rank'] = range(1, len(df_scores_11) + 1)

csv_out_11 = OUT_DIR / "Tier1_Composite_Scores_26Models.csv"
df_scores_11.to_csv(csv_out_11, sep=';', decimal=',', float_format='%.3f')
print(f"\nCSV exported to: {csv_out_11}")

print("\n--- TIER 1 COMPOSITE SKILL SCORES (26 CMIP6 MODELS) ---")
print(df_scores_11[['Rank', 'DJF', 'MAM', 'JJA', 'SON', 'Trans_Mean', 'Seasonal_Mean', 'ALL']].to_string())

print("\n--- LATEX TABLE OUTPUT (26 CMIP6 MODELS) ---")
print(r"\begin{table}[htbp]")
print(r"\centering")
print(r"\caption{Tier 1 composite skill scores (0--4 scale; Eq.~1) and overall ranking of the 26 CMIP6 models over MATOPIBA (1979--2014) on the $2.80^{\circ}$ screening grid relative to CPC observations.}")
print(r"\label{tab:tier1_ranking}")
print(r"\resizebox{\textwidth}{!}{%")
print(r"\begin{tabular}{clccccccc}")
print(r"\hline")
print(r"Rank & Model ID & DJF & MAM & JJA & SON & Transition (MAM--SON) & Seasonal Mean & Annual Series \\")
print(r"\hline")
for model, r in df_scores_11.iterrows():
    mark = r"\textbf{" + model + r"}" if model.replace('-', '_') in SELECTED_SUBSET else model
    print(f"{int(r['Rank'])} & {mark} & {r['DJF']:.2f} & {r['MAM']:.2f} & {r['JJA']:.2f} & {r['SON']:.2f} & {r['Trans_Mean']:.2f} & {r['Seasonal_Mean']:.2f} & {r['ALL']:.2f} \\\\")
print(r"\hline")
print(r"\end{tabular}}")
print(r"\end{table}")

# --- 1B: Multi-Model Ensemble (MME, 26 Models) and Selected Subset Ensemble (ENSMEAN, 3 Models) ---
models_data_s1 = dict(models_data_t1)
all_series_s1 = [df['precip'] for df in models_data_s1.values() if df is not None]
selected_series_s1 = [models_data_s1[m]['precip'] for m in SELECTED_SUBSET if m in models_data_s1 and models_data_s1[m] is not None]

if all_series_s1:
    mme_precip = pd.concat(all_series_s1, axis=1).mean(axis=1)
    models_data_s1['MME'] = pd.DataFrame({'month': obs_df_t1['month'], 'precip': mme_precip}, index=obs_df_t1.index)

if selected_series_s1:
    ensmean_precip = pd.concat(selected_series_s1, axis=1).mean(axis=1)
    models_data_s1['ENSMEAN'] = pd.DataFrame({'month': obs_df_t1['month'], 'precip': ensmean_precip}, index=obs_df_t1.index)

ranking_seasons_s1 = {s: [] for s in seasons_en.keys()}

print("\n" + "=" * 115)
print(f"{'SEASON':<15} | {'MODEL':<25} | {'CORR (r)':<12} | {'STD (mm/month)':<15} | {'BIAS (mm/month)':<15}")
print("=" * 115)

for s_name, s_months in seasons_en.items():
    obs_s = obs_df_t1[obs_df_t1['month'].isin(s_months)]['precip'].dropna()
    ref_mean = obs_s.mean()
    print(f"{season_labels[s_name]:<15} | {'REFERENCE (Obs)':<25} | {'1.00':<12} | {obs_s.std():<15.2f} | {'0.00':<15}")
    
    for m_name, m_df in models_data_s1.items():
        if m_df is not None:
            m_s = m_df[m_df['month'].isin(s_months)]['precip'].dropna()
            comb = pd.concat([obs_s, m_s], axis=1).dropna()
            if len(comb) > 1:
                y_true = comb.iloc[:, 0]
                y_pred = comb.iloc[:, 1]
                corr = np.corrcoef(y_true, y_pred)[0, 1]
                bias = y_pred.mean() - ref_mean
                
                res_data = {'model': m_name, 'corr': corr, 'bias': bias, 'std': y_pred.std()}
                ranking_seasons_s1[s_name].append(res_data)
                
                name_display = f"*** {m_name} ***" if m_name in ['ENSMEAN', 'MME'] else m_name
                print(f"{'':<15} | {name_display:<25} | {corr:>11.2f} | {y_pred.std():>14.2f} | {bias:>14.2f}")

print("\n" + "#" * 75)
print(f"{'SEASONAL RANKING: TOP 5 + ENSMEAN (3 MODELS) + MME (26 MODELS)':^75}")
print("#" * 75)

for s_name, s_results in ranking_seasons_s1.items():
    sorted_models = sorted(
        [r for r in s_results if r['model'] not in ['ENSMEAN', 'MME']],
        key=lambda x: x['corr'], reverse=True
    )
    ensmean_res = next((r for r in s_results if r['model'] == 'ENSMEAN'), None)
    mme_res = next((r for r in s_results if r['model'] == 'MME'), None)
    
    print(f"\n>>> {season_labels[s_name]}:")
    print(f"{'Rank':<5} | {'Model':<25} | {'Corr (r)':<10} | {'Bias (mm/month)':<15}")
    print("-" * 75)
    for rank, data in enumerate(sorted_models[:5], 1):
        print(f"{rank:<5} | {data['model']:<25} | {data['corr']:>8.2f} | {data['bias']:>14.2f}")
    print("-" * 75)
    if ensmean_res:
        print(f"{'SUB':<5} | {'ENSMEAN (Top 3 Subset)':<25} | {ensmean_res['corr']:>8.2f} | {ensmean_res['bias']:>14.2f}")
    if mme_res:
        print(f"{'ALL':<5} | {'MME (All 26 Models)':<25} | {mme_res['corr']:>8.2f} | {mme_res['bias']:>14.2f}")


# ==============================================================================
# SECTION 2: TAYLOR DIAGRAM STATISTICS ON UNIFORM 2.80° GRID
# ==============================================================================
print("\n" + "#" * 100)
print("SECTION 2: TAYLOR DIAGRAM STATISTICS ON UNIFORM 2.80° GRID")
print("#" * 100)

res_cons_s2 = 2.80
target_lat_s2 = np.arange(-22, 10, res_cons_s2)
target_lon_s2 = np.arange(-62, -32, res_cons_s2)

def load_and_mask_s2(filepath, gdf):
    try:
        ds = xr.open_dataset(filepath)
        if not np.issubdtype(ds.time.dtype, np.datetime64):
            ds['time'] = ds.indexes['time'].to_datetimeindex()
            
        ren_dict = {k: 'lat' for k in ['latitude', 'nav_lat', 'LAT'] if k in ds.coords}
        ren_dict.update({k: 'lon' for k in ['longitude', 'nav_lon', 'LON'] if k in ds.coords})
        if ren_dict:
            ds = ds.rename(ren_dict)

        if ds.lon.max() > 180:
            ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180)).sortby('lon')
        ds = ds.sortby('lat')
        
        ds = ds.sel(time=slice("1979-01-01", "2014-12-31"))
        ds = ds.interp(lat=target_lat_s2, lon=target_lon_s2, method='linear')
        
        mask = regionmask.mask_3D_geopandas(gdf, ds.lon, ds.lat)
        weights = np.cos(np.deg2rad(ds.lat))
        
        v_name = next(var for var in ['pr', 'precip', 'tp'] if var in ds.data_vars)
        ds_masked = ds[v_name].where(mask.isel(region=0)).weighted(weights).mean(dim=['lat', 'lon'])
        
        df = ds_masked.to_dataframe().reset_index()
        df['time'] = pd.to_datetime([f"{d.year:04d}-{d.month:02d}-01" for d in df['time']])
        df = df.set_index('time')
        df['month'] = df.index.month
        
        if df[v_name].max() < 0.1:
            df[v_name] = df[v_name] * 86400.0 * df.index.days_in_month
            
        return df[['month', v_name]].rename(columns={v_name: 'precip'})
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return None

obs_df_s2 = load_and_mask_s2(DIR_CMIP6_SCREENING / OBSERVED_FILE_COARSE, GDF_MATOPIBA)
models_data_s2 = {
    name: load_and_mask_s2(DIR_CMIP6_SCREENING / config['file'], GDF_MATOPIBA)
    for name, config in model_configs_t1.items()
}

for s_name, s_months in seasons_en.items():
    obs_s = obs_df_s2[obs_df_s2['month'].isin(s_months)]['precip'].dropna()
    ref_std = obs_s.std()
    print(f"\n>>> [TAYLOR] {season_labels[s_name]} | Ref STD = {ref_std:.3f} mm/month")
    print(f"{'Model':<25} | {'Corr (r)':<10} | {'STD (mm/month)':<15} | {'STD Ratio':<10}")
    print("-" * 70)
    for m_name in model_configs_t1.keys():
        m_df = models_data_s2[m_name]
        if m_df is not None:
            m_s = m_df[m_df['month'].isin(s_months)]['precip'].dropna()
            combined = pd.concat([obs_s, m_s], axis=1).dropna()
            if len(combined) > 1:
                r_value = np.corrcoef(combined.iloc[:, 0], combined.iloc[:, 1])[0, 1]
                s_val = combined.iloc[:, 1].std()
                print(f"{m_name:<25} | {r_value:>9.4f} | {s_val:>14.3f} | {s_val/ref_std:>9.3f}")


# ==============================================================================
# SECTION 3: CLIMATOLOGICAL SEASONAL CYCLE (mm/month, JAN–DEC)
# ==============================================================================
print("\n" + "#" * 100)
print("SECTION 3: CLIMATOLOGICAL MEAN SEASONAL CYCLE (mm/month, JAN–DEC)")
print("#" * 100)

def get_monthly_series_s3(filepath, gdf, target_grid):
    try:
        ds = xr.open_dataset(filepath, decode_times=True, use_cftime=True)
        
        rename_dict = {k: 'lat' for k in ['latitude', 'nav_lat'] if k in ds.coords}
        rename_dict.update({k: 'lon' for k in ['longitude', 'nav_lon'] if k in ds.coords})
        if rename_dict:
            ds = ds.rename(rename_dict)
        
        if ds.lon.max() > 180:
            ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180)).sortby('lon')
        ds = ds.sortby('lat')

        if target_grid is not None:
            ds = ds.interp(lat=target_grid.lat, lon=target_grid.lon, method='linear')
        
        if ds.indexes['time'].__class__.__name__ != 'DatetimeIndex':
            ds['time'] = ds.indexes['time'].to_datetimeindex()
            
        ds = ds.sel(time=slice("1979-01-01", "2014-12-31"))
        
        mask = regionmask.mask_3D_geopandas(gdf, ds.lon, ds.lat)
        weights = np.cos(np.deg2rad(ds.lat))
        
        v = next((var for var in ['pr', 'precip', 'tp'] if var in ds.data_vars), list(ds.data_vars)[0])
        ts = ds[v].where(mask.isel(region=0)).weighted(weights).mean(dim=['lat', 'lon'])
        
        df = ts.to_series().dropna().to_frame()
        df.columns = ['precip']
        df.index = pd.to_datetime(df.index).map(lambda x: x.replace(day=1)).tz_localize(None)
        
        if df['precip'].max() < 0.1:
            df['precip'] = df['precip'] * 86400.0 * df.index.days_in_month
            
        return df
    except Exception as e:
        print(f"Warning: Error processing {os.path.basename(filepath)}: {e}")
        return None

df_final_s3 = get_monthly_series_s3(DIR_CMIP6_SCREENING / OBSERVED_FILE_COARSE, GDF_MATOPIBA, coarsest_ref)
df_final_s3.columns = ['REFERENCE']

for fname in nc_files_tier1:
    m_name = fname.split('_MATOPIBA')[0].upper()
    m_df = get_monthly_series_s3(DIR_CMIP6_SCREENING / fname, GDF_MATOPIBA, coarsest_ref)
    if m_df is not None:
        m_df = m_df.reindex(df_final_s3.index, method='nearest', tolerance=pd.Timedelta('16 days'))
        df_final_s3[m_name] = m_df['precip']

df_final_s3 = df_final_s3.dropna()
climatology_s3 = df_final_s3.groupby(df_final_s3.index.month).mean()
models_s3 = [col for col in climatology_s3.columns if col != 'REFERENCE']
valid_subset_s3 = [m for m in SELECTED_SUBSET if m in climatology_s3.columns]

summary_s3 = pd.DataFrame({
    'CPC_Ref': climatology_s3['REFERENCE'],
    'MME_26': climatology_s3[models_s3].mean(axis=1),
    'ENSMEAN_3': climatology_s3[valid_subset_s3].mean(axis=1),
    'Spread_Min': climatology_s3[models_s3].min(axis=1),
    'Spread_Max': climatology_s3[models_s3].max(axis=1)
})
for m in valid_subset_s3:
    summary_s3[m] = climatology_s3[m]
summary_s3.index = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

print("\n--- MONTHLY CLIMATOLOGY (CPC vs MME vs ENSMEAN vs SELECTED SUBSET) ---")
print(summary_s3.round(2).to_string())


# ==============================================================================
# SECTION 4: REGIONAL SEASONAL PRECIPITATION AND BIAS AT 1.25° vs ERA5
# ==============================================================================
print("\n" + "#" * 100)
print("SECTION 4: REGIONAL PRECIPITATION EVALUATION AT 1.25° (mm/day, ERA5 vs ENSMEAN vs SUBSET)")
print("#" * 100)

res_cons_s4 = 1.25
fine_lat_s4 = np.arange(-26, 16, res_cons_s4)
fine_lon_s4 = np.arange(-72, -28, res_cons_s4)
mask_grid_s4 = regionmask.mask_3D_geopandas(GDF_MATOPIBA, fine_lon_s4, fine_lat_s4).isel(region=0)
weights_s4 = xr.DataArray(np.cos(np.deg2rad(fine_lat_s4)), coords={'lat': fine_lat_s4}, dims=['lat'])

model_files_map_s4 = {
    'FIO-ESM-2-0': "fio_esm_2_0_TOTAL_AREA.nc", 
    'TAIESM1': "taiesm1_TOTAL_AREA.nc",
    'CMCC-CM2-SR5': "cmcc_cm2_sr5_TOTAL_AREA.nc"
}

def get_precip_data_s4(fpath, season):
    if not os.path.exists(fpath):
        return None
    try:
        ds = xr.open_dataset(fpath)
        rename_dict = {
            'pr': 'pr', 'tp': 'pr', 'longitude': 'lon', 'latitude': 'lat',
            'valid_time': 'time', 'expver': 'expver'
        }
        ds = ds.rename({k: v for k, v in rename_dict.items() if k in ds.variables or k in ds.coords})
        if 'expver' in ds.dims:
            ds = ds.sel(expver=1, drop=True)
        ds = ds.sel(time=slice("1979-01-01", "2014-12-31"))
        ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180)).sortby(['lat', 'lon'])
        
        ds_sea = ds.sel(time=ds.time.dt.season == season).mean('time')
        v_name = 'pr' if 'pr' in ds_sea.variables else list(ds_sea.data_vars)[0]
        pr_val = ds_sea[v_name]
        if pr_val.max() < 0.5:
            pr_val = pr_val * 1000.0
            
        data_interp = pr_val.interp(lat=fine_lat_s4, lon=fine_lon_s4, method='linear')
        ds.close()
        return data_interp
    except Exception:
        return None

def reg_mean_s4(da):
    return float(da.where(mask_grid_s4).weighted(weights_s4).mean(dim=['lat', 'lon']).values)

print(f"{'SEASON':<8} | {'ERA5':>9} | {'ENSMEAN':>9} | {'Bias ENS':>9} | {'FIO-ESM':>9} | {'Bias FIO':>9} | {'TAIESM1':>9} | {'Bias TAI':>9} | {'CMCC':>9} | {'Bias CMC':>9}")
print("-" * 115)
for sea in ['DJF', 'MAM', 'JJA', 'SON']:
    ref_da = get_precip_data_s4(ERA5_PRECIP_FILE, sea)
    indiv_da = {name: get_precip_data_s4(DIR_PRECIP_HIGHRES / f, sea) for name, f in model_files_map_s4.items()}
    valid_list = [v for v in indiv_da.values() if v is not None]
    ens_da = xr.concat(valid_list, dim='model').mean('model') if valid_list else None

    v_ref = reg_mean_s4(ref_da)
    v_ens = reg_mean_s4(ens_da)
    v_fio = reg_mean_s4(indiv_da['FIO-ESM-2-0'])
    v_tai = reg_mean_s4(indiv_da['TAIESM1'])
    v_cmc = reg_mean_s4(indiv_da['CMCC-CM2-SR5'])
    print(f"{sea:<8} | {v_ref:9.3f} | {v_ens:9.3f} | {v_ens-v_ref:9.3f} | {v_fio:9.3f} | {v_fio-v_ref:9.3f} | {v_tai:9.3f} | {v_tai-v_ref:9.3f} | {v_cmc:9.3f} | {v_cmc-v_ref:9.3f}")


# ==============================================================================
# SECTION 5: HYDROMETEOROLOGICAL LEAD-LAG COUPLING (PRECIPITATION vs VIMFD, N_eff)
# ==============================================================================
print("\n" + "#" * 100)
print("SECTION 5: HYDROMETEOROLOGICAL COUPLING (RAW SERIES AND DESEASONALIZED ANOMALIES WITH N_eff)")
print("#" * 100)

def prepare_dataset_s5(fpath, is_vimfd=False):
    if not fpath.exists():
        print(f"File not found: {fpath.name}")
        return None
    ds = xr.open_dataset(fpath)
    ren = {
        'latitude': 'lat', 'longitude': 'lon', 'lat': 'lat', 'lon': 'lon',
        'valid_time': 'time', 'time': 'time',
        'tp': 'pr', 'pr': 'pr', 'total_precipitation': 'pr',
        'u': 'u', 'ua': 'u', 'v': 'v', 'va': 'v', 
        'q': 'q', 'hus': 'q', 'specific_humidity': 'q'
    }
    rename_dict = {k: v for k, v in ren.items() if k in ds.coords or k in ds.variables}
    ds = ds.rename(rename_dict)
    
    if not is_vimfd:
        for dim in ['pressure_level', 'lev', 'plev', 'expver', 'number']:
            if dim in ds.dims:
                if ds.sizes[dim] > 1:
                    target = 85000 if ds[dim].max() > 2000 else 850
                    ds = ds.sel({dim: target}, method='nearest')
                else:
                    ds = ds.isel({dim: 0})
                ds = ds.drop_vars(dim, errors='ignore')

    if not isinstance(ds.indexes['time'], pd.DatetimeIndex):
        ds['time'] = ds.indexes['time'].to_datetimeindex()
        
    ds = ds.sel(time=slice("1979-01-01", "2014-12-31")).sortby(['lat', 'lon'])
    if ds.lon.max() > 180: 
        ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180)).sortby('lon')
    return ds

def calculate_vertical_integrated_vimfd_s5(ds):
    g = 9.80665
    R_earth = 6371000.0
    v_dim = None
    for dim in ['plev', 'level', 'pressure_level', 'lev']:
        if dim in ds.dims and ds.sizes[dim] > 1:
            v_dim = dim
            break

    if v_dim is None:
        uq_int = ds['u'] * ds['q']
        vq_int = ds['v'] * ds['q']
    else:
        if np.max(ds[v_dim].values) < 2000:
            ds[v_dim] = ds[v_dim] * 100.0
        ds = ds.sortby(v_dim, ascending=False)
        uq = ds['u'] * ds['q']
        vq = ds['v'] * ds['q']
        uq_int = -uq.integrate(v_dim) / g
        vq_int = -vq.integrate(v_dim) / g
    
    cos_lat = np.cos(np.deg2rad(ds.lat))
    duq_dlon = uq_int.differentiate('lon') * (180.0 / np.pi)
    dvq_dlat = vq_int.differentiate('lat') * (180.0 / np.pi)
    
    zonal_div = duq_dlon / (R_earth * cos_lat)
    meridional_div = dvq_dlat / R_earth
    
    vimfd = (zonal_div + meridional_div) * 86400.0
    vimfd.name = 'vimfd'
    return vimfd

def extract_series_and_anom_s5(ds, is_vimfd=False):
    mask = regionmask.mask_3D_geopandas(GDF_MATOPIBA, ds.lon, ds.lat)
    weights = np.cos(np.deg2rad(ds.lat))
    if is_vimfd:
        da_vimfd = calculate_vertical_integrated_vimfd_s5(ds)
        ts_raw = da_vimfd.where(mask.isel(region=0)).weighted(weights).mean(dim=['lat', 'lon']).to_series()
    else:
        v_pr = 'pr' if 'pr' in ds.variables else list(ds.data_vars)[0]
        data = ds[v_pr]
        if data.max() < 0.1: 
            data = data * 1000.0 * 86400.0
        ts_raw = data.where(mask.isel(region=0)).weighted(weights).mean(dim=['lat', 'lon']).to_series()
        
    ts_raw.index = pd.to_datetime([pd.Timestamp(d).replace(day=1) for d in ts_raw.index])
    ts_anom = ts_raw.groupby(ts_raw.index.month).transform(lambda x: x - x.mean())
    return ts_raw.dropna(), ts_anom.dropna()

def check_significance_nef_s5(x, y, label, lag_name):
    n = len(x)
    r, _ = pearsonr(x, y)
    rho1 = x.autocorr(lag=1)
    rho2 = y.autocorr(lag=1)
    if pd.isna(rho1) or pd.isna(rho2):
        nef = n
    else:
        nef = n * ((1 - rho1 * rho2) / (1 + rho1 * rho2))
        nef = max(min(nef, n), 3)
    t_stat = r * np.sqrt((nef - 2) / (1 - r**2))
    p_value = 2 * (1 - t.cdf(abs(t_stat), df=nef-2))
    print(f"     -> [{lag_name}] N: {n} | Neff: {nef:.1f} | r: {r:.3f} | p-val: {p_value:.4e}")
    return r, p_value

targets_s5 = [
    ('ERA5 (Reference)', ERA5_DYN_FILE, ERA5_DYN_FILE), 
    ('FIO-ESM-2-0', DIR_PRECIP_HIGHRES / "fio_esm_2_0_TOTAL_AREA.nc", DIR_DYNAMICS / "fio_esm_2_0_DINAMICA_PerfilVertical_1979_2014.nc"),
    ('TAIESM1', DIR_PRECIP_HIGHRES / "taiesm1_TOTAL_AREA.nc", DIR_DYNAMICS / "taiesm1_DINAMICA_PerfilVertical_1979_2014.nc"),
    ('CMCC-CM2-SR5', DIR_PRECIP_HIGHRES / "cmcc_cm2_sr5_TOTAL_AREA.nc", DIR_DYNAMICS / "cmcc_cm2_sr5_DINAMICA_PerfilVertical_1979_2014.nc")
]

model_names_s5 = [t[0] for t in targets_s5]
df_raw_lag1 = pd.Series(index=model_names_s5, dtype=float)
df_raw_lag0 = pd.Series(index=model_names_s5, dtype=float)
df_anom_lag1 = pd.Series(index=model_names_s5, dtype=float)
df_anom_lag0 = pd.Series(index=model_names_s5, dtype=float)
df_p_val_lag1 = pd.Series(index=model_names_s5, dtype=float)
df_p_val_lag0 = pd.Series(index=model_names_s5, dtype=float)

for label, p_file, d_file in targets_s5:
    print(f"Processing coupling metrics: {label}")
    ds_p = prepare_dataset_s5(p_file, is_vimfd=False)
    ds_d = prepare_dataset_s5(d_file, is_vimfd=True)
    if ds_p is not None and ds_d is not None:
        pr_raw, pr_anom = extract_series_and_anom_s5(ds_p, is_vimfd=False)
        vimfd_raw, vimfd_anom = extract_series_and_anom_s5(ds_d, is_vimfd=True)
        
        comb_b = pd.concat([pr_raw, vimfd_raw], axis=1).dropna()
        if not comb_b.empty:
            df_raw_lag1[label] = comb_b.iloc[:, 0].corr(comb_b.iloc[:, 1].shift(1))
            df_raw_lag0[label] = comb_b.iloc[:, 0].corr(comb_b.iloc[:, 1])
            print(f"     -> [RAW Lag  0] r: {df_raw_lag0[label]:.3f} | [RAW Lag -1] r: {df_raw_lag1[label]:.3f}")
        
        comb_a = pd.concat([pr_anom, vimfd_anom], axis=1).dropna()
        if not comb_a.empty:
            r_lag0, p_lag0 = check_significance_nef_s5(comb_a.iloc[:, 0], comb_a.iloc[:, 1], label, "ANOM Lag  0")
            vimfd_shifted = comb_a.iloc[:, 1].shift(1)
            valid_idx = vimfd_shifted.notna()
            r_lag1, p_lag1 = check_significance_nef_s5(comb_a.loc[valid_idx, comb_a.columns[0]], vimfd_shifted[valid_idx], label, "ANOM Lag -1")
            
            df_anom_lag1[label] = r_lag1
            df_anom_lag0[label] = r_lag0
            df_p_val_lag1[label] = p_lag1
            df_p_val_lag0[label] = p_lag0
    if ds_p is not None: ds_p.close()
    if ds_d is not None: ds_d.close()

df_coupling_summary = pd.DataFrame({
    'Raw_Lag0': df_raw_lag0,
    'Raw_Lag-1': df_raw_lag1,
    'Anom_Lag0': df_anom_lag0,
    'p_Lag0': df_p_val_lag0,
    'Anom_Lag-1': df_anom_lag1,
    'p_Lag-1': df_p_val_lag1
})
print("\n--- HYDROMETEOROLOGICAL COUPLING SUMMARY ---")
print(df_coupling_summary.to_string())


# ==============================================================================
# SECTION 6: SPATIAL DYNAMICS AT 1.25° (IVT_MAG, VIMFD SCORES, REGIONAL MEANS, N_eff SIGNIFICANCE)
# ==============================================================================
print("\n" + "#" * 100)
print("SECTION 6: SPATIAL MOISTURE TRANSPORT DYNAMICS AT 1.25° (SCORES, REGIONAL MEANS, AND N_eff P-VALUES)")
print("#" * 100)

res_cons_dyn = 1.25
fine_lat_dyn = np.arange(-22, 10 + res_cons_dyn, res_cons_dyn)
fine_lon_dyn = np.arange(-62, -32 + res_cons_dyn, res_cons_dyn)

seasons_dict_dyn = {
    'DJF': 'SEASON: Summer (DJF)',
    'MAM': 'SEASON: Autumn (MAM)',
    'JJA': 'SEASON: Winter (JJA)',
    'SON': 'SEASON: Spring (SON)'
}
season_months_dyn = {'DJF': [12, 1, 2], 'MAM': [3, 4, 5], 'JJA': [6, 7, 8], 'SON': [9, 10, 11]}

model_files_dyn = {
    'FIO-ESM-2-0': "fio_esm_2_0_DINAMICA_PerfilVertical_1979_2014.nc",
    'TAIESM1': "taiesm1_DINAMICA_PerfilVertical_1979_2014.nc",
    'CMCC-CM2-SR5': "cmcc_cm2_sr5_DINAMICA_PerfilVertical_1979_2014.nc"
}

mask_3d_dyn = regionmask.mask_3D_geopandas(GDF_MATOPIBA, fine_lon_dyn, fine_lat_dyn)
mask_2d_dyn = mask_3d_dyn.isel(region=0)
weights_dyn = xr.DataArray(np.cos(np.deg2rad(fine_lat_dyn)), coords={'lat': fine_lat_dyn}, dims=['lat'])

# --- 6A: Dynamic Composite Skill Scores (IVT_MAG and VIMFD) ---
def compute_dynamic_operators_s6(ds):
    g = 9.80665
    R_earth = 6371000.0
    v_dim = next((d for d in ['plev', 'level', 'pressure_level', 'lev'] if d in ds.dims and ds.sizes[d] > 1), None)
    if v_dim is None:
        uq_int = ds['u'] * ds['q']
        vq_int = ds['v'] * ds['q']
    else:
        if np.max(ds[v_dim].values) < 2000:
            ds[v_dim] = ds[v_dim] * 100.0
        ds = ds.sortby(v_dim, ascending=False)
        uq = ds['u'] * ds['q']
        vq = ds['v'] * ds['q']
        uq_int = -uq.integrate(v_dim) / g
        vq_int = -vq.integrate(v_dim) / g

    ivt_mag = np.sqrt(uq_int**2 + vq_int**2)
    cos_lat = np.cos(np.deg2rad(ds.lat))
    duq_dlon = uq_int.differentiate('lon') * (180.0 / np.pi)
    dvq_dlat = vq_int.differentiate('lat') * (180.0 / np.pi)
    vimfd = ((duq_dlon / (R_earth * cos_lat)) + (dvq_dlat / R_earth)) * 86400.0
    return ivt_mag, vimfd

def load_seasonal_fields_s6(fpath, season):
    ds = xr.open_dataset(fpath)
    rename_dict = {
        'ua': 'u', 'va': 'v', 'hus': 'q',
        'longitude': 'lon', 'latitude': 'lat',
        'valid_time': 'time', 'pressure_level': 'lev'
    }
    ds = ds.rename({k: v for k, v in rename_dict.items() if k in ds})
    if 'expver' in ds.dims:
        ds = ds.sel(expver=1, drop=True)
    ds = xr.decode_cf(ds)
    ds = ds.sel(time=slice("1979-01-01", "2014-12-31"))
    ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180)).sortby(['lat', 'lon'])
    ds_sea = ds.sel(time=ds.time.dt.season == season).mean('time')
    ivt_mag, vimfd = compute_dynamic_operators_s6(ds_sea)
    ivt_interp = ivt_mag.interp(lat=fine_lat_dyn, lon=fine_lon_dyn)
    vimfd_interp = vimfd.interp(lat=fine_lat_dyn, lon=fine_lon_dyn)
    ds.close()
    return ivt_interp, vimfd_interp

def compute_spatial_metrics_s6(mod_da, ref_da, mask_2d):
    m_vals = mod_da.where(mask_2d).values.flatten()
    r_vals = ref_da.where(mask_2d).values.flatten()
    valid = ~np.isnan(m_vals) & ~np.isnan(r_vals)
    m_vals = m_vals[valid]
    r_vals = r_vals[valid]
    r = np.corrcoef(m_vals, r_vals)[0, 1]
    abs_bias = np.abs(np.mean(m_vals - r_vals))
    rmse = np.sqrt(np.mean((m_vals - r_vals)**2))
    return r, abs_bias, rmse

def minmax_norm_s6(series, invert=False):
    s_min, s_max = series.min(), series.max()
    if np.isclose(s_max, s_min):
        return pd.Series(1.0, index=series.index)
    if invert:
        return (s_max - series) / (s_max - s_min)
    return (series - s_min) / (s_max - s_min)

def calculate_season_scores_s6(era5_field, model_fields_dict, mask_2d):
    records = {}
    for name, field in model_fields_dict.items():
        r, bias, rmse = compute_spatial_metrics_s6(field, era5_field, mask_2d)
        records[name] = {'r': r, 'bias': bias, 'rmse': rmse}
    df = pd.DataFrame(records).T
    norm_r = minmax_norm_s6(df['r'], invert=False)
    norm_bias = minmax_norm_s6(df['bias'], invert=True)
    norm_rmse = minmax_norm_s6(df['rmse'], invert=True)
    score = ((norm_r + norm_bias + norm_rmse) / 3.0) * 4.0
    return score

print("\n--- DYNAMIC COMPOSITE SKILL SCORES (IVT_MAG AND VIMFD) ---")
for sea_code, sea_title in seasons_dict_dyn.items():
    era5_ivt, era5_vimfd = load_seasonal_fields_s6(ERA5_DYN_FILE, sea_code)
    ivt_dict, vimfd_dict = {}, {}
    for m_name, fname in model_files_dyn.items():
        m_ivt, m_vimfd = load_seasonal_fields_s6(DIR_DYNAMICS / fname, sea_code)
        ivt_dict[m_name] = m_ivt
        vimfd_dict[m_name] = m_vimfd
        
    ens_ivt = xr.concat(list(ivt_dict.values()), dim='model').mean('model')
    ens_vimfd = xr.concat(list(vimfd_dict.values()), dim='model').mean('model')
    
    all_ivt = {'ENSMEAN (Ensemble)': ens_ivt, **ivt_dict}
    all_vimfd = {'ENSMEAN (Ensemble)': ens_vimfd, **vimfd_dict}
    
    score_ivt = calculate_season_scores_s6(era5_ivt, all_ivt, mask_2d_dyn)
    score_vimfd = calculate_season_scores_s6(era5_vimfd, all_vimfd, mask_2d_dyn)
    
    df_scores_dyn = pd.DataFrame({'IVT_MAG': score_ivt, 'VIMFD': score_vimfd})
    df_scores_dyn['OVERALL'] = df_scores_dyn[['IVT_MAG', 'VIMFD']].mean(axis=1)
    ens_row = df_scores_dyn.loc[['ENSMEAN (Ensemble)']]
    indiv_rows = df_scores_dyn.drop('ENSMEAN (Ensemble)').sort_values(by='OVERALL', ascending=False)
    table_out = pd.concat([ens_row, indiv_rows])
    
    print(f"\n>>> {sea_title}:")
    print(table_out.round(3).to_string())

# --- 6B: Regional Area-Weighted Seasonal Mean VIMFD over MATOPIBA (mm/day) ---
def compute_vertical_integrated_dynamics_s8(ds):
    g = 9.80665
    R_earth = 6371000.0
    v_dim = None
    for dim in ['plev', 'level', 'pressure_level', 'lev']:
        if dim in ds.dims and ds.sizes[dim] > 1:
            v_dim = dim
            break

    if v_dim is None:
        uq_int = (ds['u'] * ds['q']).fillna(0.0)
        vq_int = (ds['v'] * ds['q']).fillna(0.0)
    else:
        if np.max(ds[v_dim].values) < 2000:
            ds[v_dim] = ds[v_dim] * 100.0
        ds = ds.sortby(v_dim, ascending=False)
        uq = (ds['u'] * ds['q']).fillna(0.0)
        vq = (ds['v'] * ds['q']).fillna(0.0)
        uq_int = -uq.integrate(v_dim) / g
        vq_int = -vq.integrate(v_dim) / g

    dlat_rad = np.deg2rad(ds.lat)
    cos_lat = np.cos(dlat_rad)
    duq_dlon = uq_int.differentiate('lon') * (180.0 / np.pi)
    dvq_dlat = vq_int.differentiate('lat') * (180.0 / np.pi)
    zonal_div = duq_dlon / (R_earth * cos_lat)
    meridional_div = dvq_dlat / R_earth
    vimfd = (zonal_div + meridional_div) * 86400.0
    vimfd_da = xr.DataArray(vimfd, coords=[ds.lat, ds.lon], dims=['lat', 'lon'], name='vimfd')
    return vimfd_da

def get_data_s8(fpath, season):
    ds = xr.open_dataset(fpath)
    rename_dict = {
        'ua': 'u', 'va': 'v', 'hus': 'q',
        'longitude': 'lon', 'latitude': 'lat',
        'valid_time': 'time', 'pressure_level': 'lev'
    }
    ds = ds.rename({k: v for k, v in rename_dict.items() if k in ds})
    if 'expver' in ds.dims:
        ds = ds.sel(expver=1, drop=True)
    ds = xr.decode_cf(ds)
    ds = ds.sel(time=slice("1979-01-01", "2014-12-31"))
    ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180)).sortby(['lat', 'lon'])
    ds_sea = ds.sel(time=ds.time.dt.season == season).mean('time')
    vimfd = compute_vertical_integrated_dynamics_s8(ds_sea)
    vimfd_interp = vimfd.interp(lat=fine_lat_dyn, lon=fine_lon_dyn)
    ds.close()
    return vimfd_interp

def regional_mean_s8(da):
    masked = da.where(mask_3d_dyn.isel(region=0))
    return float(masked.weighted(weights_dyn).mean(dim=['lat', 'lon']).values)

print("\n--- REGIONAL SEASONAL MEAN VIMFD OVER MATOPIBA (mm/day) ---")
print("=" * 85)
print(f"{'SEASON':<8} | {'ERA5':>10} | {'ENSMEAN':>10} | {'FIO-ESM':>10} | {'TAIESM1':>10} | {'CMCC-SR5':>10}")
print("-" * 85)
for sea in ['DJF', 'MAM', 'JJA', 'SON']:
    ref_m = get_data_s8(ERA5_DYN_FILE, sea)
    indiv_m = {m_key: get_data_s8(DIR_DYNAMICS / fname, sea) for m_key, fname in model_files_dyn.items()}
    ens_m = xr.concat(list(indiv_m.values()), dim='model').mean('model')
    print(f"{sea:<8} | {regional_mean_s8(ref_m):10.3f} | {regional_mean_s8(ens_m):10.3f} | "
          f"{regional_mean_s8(indiv_m['FIO-ESM-2-0']):10.3f} | {regional_mean_s8(indiv_m['TAIESM1']):10.3f} | "
          f"{regional_mean_s8(indiv_m['CMCC-CM2-SR5']):10.3f}")
print("=" * 85)

# --- 6C: Grid-Point Temporal Significance (N_eff-Adjusted p-values) for Monthly VIMFD ---
def compute_monthly_vimfd_s9(fpath):
    ds = xr.open_dataset(fpath)
    rename_dict = {
        'ua': 'u', 'va': 'v', 'hus': 'q',
        'longitude': 'lon', 'latitude': 'lat',
        'valid_time': 'time', 'pressure_level': 'lev'
    }
    ds = ds.rename({k: v for k, v in rename_dict.items() if k in ds})
    if 'expver' in ds.dims:
        ds = ds.sel(expver=1, drop=True)
    ds = xr.decode_cf(ds)
    ds = ds.sel(time=slice("1979-01-01", "2014-12-31"))
    ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180)).sortby(['lat', 'lon'])

    g = 9.80665
    R_earth = 6371000.0
    v_dim = next((d for d in ['plev', 'level', 'pressure_level', 'lev'] if d in ds.dims and ds.sizes[d] > 1), None)

    if v_dim is None:
        uq_int = (ds['u'] * ds['q']).fillna(0.0)
        vq_int = (ds['v'] * ds['q']).fillna(0.0)
    else:
        if np.max(ds[v_dim].values) < 2000:
            ds[v_dim] = ds[v_dim] * 100.0
        ds = ds.sortby(v_dim, ascending=False)
        uq = (ds['u'] * ds['q']).fillna(0.0)
        vq = (ds['v'] * ds['q']).fillna(0.0)
        uq_int = -uq.integrate(v_dim) / g
        vq_int = -vq.integrate(v_dim) / g

    cos_lat = np.cos(np.deg2rad(ds.lat))
    duq_dlon = uq_int.differentiate('lon') * (180.0 / np.pi)
    dvq_dlat = vq_int.differentiate('lat') * (180.0 / np.pi)
    vimfd = ((duq_dlon / (R_earth * cos_lat)) + (dvq_dlat / R_earth)) * 86400.0

    vimfd_interp = vimfd.interp(lat=fine_lat_dyn, lon=fine_lon_dyn)
    months = vimfd_interp.time.dt.month.values
    vimfd_interp = vimfd_interp.assign_coords(month=('time', months))
    ds.close()
    return vimfd_interp

def compute_neff_pvalue_grid_s9(mod_da, ref_da, months_list):
    m_sub = mod_da.where(mod_da.month.isin(months_list), drop=True).values
    r_sub = ref_da.where(ref_da.month.isin(months_list), drop=True).values
    N = m_sub.shape[0]
    pval_grid = np.full(m_sub.shape[1:], np.nan)

    for i in range(m_sub.shape[1]):
        for j in range(m_sub.shape[2]):
            x = m_sub[:, i, j]
            y = r_sub[:, i, j]
            if np.isnan(x).any() or np.isnan(y).any():
                continue
            r, _ = stats.pearsonr(x, y)
            if np.isnan(r):
                continue
            r1_x = np.corrcoef(x[:-1], x[1:])[0, 1]
            r1_y = np.corrcoef(y[:-1], y[1:])[0, 1]
            r1_x = 0.0 if np.isnan(r1_x) else r1_x
            r1_y = 0.0 if np.isnan(r1_y) else r1_y

            denom = 1.0 + r1_x * r1_y
            neff = N * (1.0 - r1_x * r1_y) / denom if denom > 0 else float(N)
            neff = np.clip(neff, 3.0, float(N))

            if abs(r) >= 0.999999:
                pval_grid[i, j] = 0.0
            else:
                t_stat = abs(r) * np.sqrt((neff - 2.0) / (1.0 - r**2))
                pval_grid[i, j] = 2.0 * stats.t.sf(t_stat, df=neff - 2.0)

    return xr.DataArray(pval_grid, coords={'lat': mod_da.lat, 'lon': mod_da.lon}, dims=['lat', 'lon'])

print("\n--- SPATIAL SIGNIFICANCE (N_eff-ADJUSTED P-VALUES) FOR MONTHLY VIMFD ---")
era5_mon_s9 = compute_monthly_vimfd_s9(ERA5_DYN_FILE)
mod_mon_dict_s9 = {name: compute_monthly_vimfd_s9(DIR_DYNAMICS / fname) for name, fname in model_files_dyn.items()}
ens_mon_s9 = xr.concat(list(mod_mon_dict_s9.values()), dim='model').mean('model')
all_members_s9 = {'ENSMEAN': ens_mon_s9, **mod_mon_dict_s9}

print(f"{'SEASON':<8} | {'MEMBER':<15} | {'MIN p-val':>12} | {'MEDIAN p-val':>13} | {'% AREA (p<0.05)':>16} | {'VALID CELLS':>15}")
print("-" * 92)
for sea in ['DJF', 'MAM', 'JJA', 'SON']:
    m_list = season_months_dyn[sea]
    for m_name, m_da in all_members_s9.items():
        p_da = compute_neff_pvalue_grid_s9(m_da, era5_mon_s9, m_list).where(mask_2d_dyn)
        valid_p = p_da.values[~np.isnan(p_da.values)]
        min_p = np.min(valid_p) if valid_p.size > 0 else np.nan
        med_p = np.median(valid_p) if valid_p.size > 0 else np.nan
        pct_sig = (np.sum(valid_p < 0.05) / valid_p.size) * 100.0 if valid_p.size > 0 else np.nan
        print(f"{sea:<8} | {m_name:<15} | {min_p:12.2e} | {med_p:13.2e} | {pct_sig:15.1f}% | {valid_p.size:15d}")

print("\n" + "=" * 100)
print("ANALYSIS COMPLETED SUCCESSFULLY.")
print("=" * 100)
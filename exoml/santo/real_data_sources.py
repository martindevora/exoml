"""
Public light-curve sources for the SANTO real-curve training set (``santo_real_data_generator``): candidate lists,
downloads, readers and the catalogues of stars to exclude (known planets, candidates and eclipsing binaries, whose
real transits or eclipses would be labelled as negatives).

Sources (native cadence):
- ``tess_20``: SPOC 20-s light curves (sectors >= 27), MAST bulk scripts.
- ``tess_120``: SPOC 2-min light curves, MAST bulk scripts.
- ``tess_ffi``: TESS-SPOC FFI light curves (1800 s in sectors 1-26, 600 s in 27-55, 200 s from 56), MAST HLSP scripts.
- ``kepler_sc``: Kepler short cadence (58.8 s; 5337 targets, one month per file), MAST.
- ``kepler_lc``: Kepler long cadence (29.4 min; one quarter per file), MAST, stars of the Kepler stellar table.
- ``ngts``: NGTS DR2 (13 s, ground-based, 72 fields, SYSREM-corrected flux), ESO catalogue TAP.
Every reader returns (time in days, normalized flux, stellar radius, stellar logg), prepared with
``prepare_light_curve``.
"""
import io
import logging
import os
import re
import subprocess
import urllib.parse

import numpy as np
import pandas as pd

from exoml.santo.santo_real_data_generator import prepare_light_curve

TESS_120_SCRIPT = 'https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sector}_lc.sh'
TESS_20_SCRIPT = 'https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sector}_fast-lc.sh'
TESS_FFI_SCRIPT = ('https://archive.stsci.edu/hlsps/tess-spoc/download_scripts/'
                   'hlsp_tess-spoc_tess_phot_s{sector:04d}_tess_v1_dl-lc.sh')
KEPLER_DIR = 'https://archive.stsci.edu/missions/kepler/lightcurves/{prefix}/{kic:09d}/'
MAST_CAOM_TAP = 'https://mast.stsci.edu/vo-tap/api/v0.1/caom/sync'
EXOPLANET_ARCHIVE_TAP = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync'
ESO_CATALOGUE_TAP = 'https://archive.eso.org/tap_cat/sync'
GAIA_TAP = 'https://gea.esac.esa.int/tap-server/tap/sync'
VIZIER = 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source={source}&-out={column}&-out.max=unlimited'
TESS_EBS = ('J/ApJS/258/16/tess-ebs', 'TIC')        # Prsa et al. 2022
KEPLER_EBS = ('J/AJ/151/68/catalog', 'KIC')         # Kirk et al. 2016 (2876 EBs)
TESS_QUALITY_BITMASK = 175      # lightkurve TessQualityFlags.DEFAULT_BITMASK
KEPLER_QUALITY_BITMASK = 1130799    # lightkurve KeplerQualityFlags.DEFAULT_BITMASK
NGTS_MAX_MAG = 13.0
MATCH_ARCSEC = 10.0


def fetch(url, path, data=None, timeout=900, get=False):
    """Downloads ``url`` to ``path`` unless it exists (``data``: form fields, sent by POST or, with ``get``, in the
    query string)."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    command = ['curl', '-s', '-f', '-L', '--retry', '3', '-m', str(timeout), '-o', path + '.part'] + (['-G'] if get else [])
    for key, value in (data or {}).items():
        command += ['--data-urlencode', f"{key}={value}"]
    subprocess.run(command + [url], check=True)
    os.replace(path + '.part', path)
    return path


def tap(url, query, path, extra=None):
    """Synchronous TAP query cached in ``path`` as csv (a VOTable or error answer is removed and raises)."""
    fields = {'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'csv', 'RESPONSEFORMAT': 'csv', 'QUERY': query,
              **(extra or {})}
    fetch(url, path, data=fields, get=url == MAST_CAOM_TAP)   # MAST ignores the format of POST queries
    with open(path) as file:
        head = file.read(200)
    if head.lstrip().startswith('<'):
        os.remove(path)
        raise RuntimeError(f"TAP answer of {url} is not csv: {head[:120]!r}")
    return pd.read_csv(path)


def ids(values):
    out = set()
    for value in values:
        match = re.search(r'(\d+)', str(value))
        if match:
            out.add(int(match.group(1)))
    return out


def vizier_ids(source, column, path):
    file = fetch(VIZIER.format(source=source, column=column), path)
    return ids(line for line in open(file) if re.match(r'^\s*\d+\s*$', line))


# ------------------------------------------------------------------------------------------------------------------
# Exclusions
# ------------------------------------------------------------------------------------------------------------------

def exclusions(cache_dir, tois=None, exofop_tois=None, extra_lcs_dirs=()):
    """
    Stars to exclude: ``tic`` (TOI hosts, confirmed-planet hosts, TESS EBs, stars of ``extra_lcs_dirs``), ``kic``
    (every KOI, Kepler EBs) and ``sky`` (RA, Dec in degrees of TOIs and confirmed-planet hosts, for surveys without
    TIC/KIC identifiers). Returns (dict of sets / arrays, counts by origin).
    """
    tic, kic, counts = set(), set(), {}
    if tois and os.path.exists(tois):
        counts['tois'] = len(found := ids(pd.read_csv(tois)['Object Id'])); tic |= found
    sky = []
    if exofop_tois and os.path.exists(exofop_tois):
        table = pd.read_csv(exofop_tois)
        counts['exofop_tois'] = len(found := ids(table['TIC ID'])); tic |= found
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        coords = SkyCoord(table['RA'].astype(str), table['Dec'].astype(str), unit=(u.hourangle, u.deg))
        sky.append(np.column_stack([coords.ra.deg, coords.dec.deg]))
    planets = tap(EXOPLANET_ARCHIVE_TAP, 'select hostname, tic_id, ra, dec from pscomppars',
                  os.path.join(cache_dir, 'catalogs', 'pscomppars_hosts.csv'))
    counts['confirmed_planets'] = len(found := ids(planets['tic_id'].dropna())); tic |= found
    sky.append(planets[['ra', 'dec']].dropna().to_numpy(dtype=float))
    counts['tess_ebs'] = len(found := vizier_ids(*TESS_EBS, os.path.join(cache_dir, 'catalogs', 'tess_ebs.tsv')))
    tic |= found
    kois = tap(EXOPLANET_ARCHIVE_TAP, 'select kepid from cumulative', os.path.join(cache_dir, 'catalogs', 'kois.csv'))
    counts['kois'] = len(found := set(kois['kepid'].astype(int))); kic |= found
    counts['kepler_ebs'] = len(found := vizier_ids(*KEPLER_EBS, os.path.join(cache_dir, 'catalogs', 'kepler_ebs.tsv')))
    kic |= found
    for directory in extra_lcs_dirs:
        if os.path.isdir(directory):
            counts[directory] = len(found := ids(n for n in os.listdir(directory) if n.startswith('TIC ')))
            tic |= found
    return {'tic': tic, 'kic': kic, 'sky': np.vstack(sky)}, counts


def near_any(ra, dec, sky, arcsec=MATCH_ARCSEC):
    """True for the positions within ``arcsec`` of any position of ``sky`` (N x 2 degrees)."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    if len(sky) == 0 or len(ra) == 0:
        return np.zeros(len(ra), bool)
    targets = SkyCoord(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg)
    catalog = SkyCoord(sky[:, 0] * u.deg, sky[:, 1] * u.deg)
    _, separation, _ = targets.match_to_catalog_sky(catalog)
    return separation.arcsec < arcsec


# ------------------------------------------------------------------------------------------------------------------
# Candidates: one row per light-curve file (source, object_id, label, url, file, extra columns)
# ------------------------------------------------------------------------------------------------------------------

def tess_candidates(source, sectors, cache_dir):
    script_url = {'tess_20': TESS_20_SCRIPT, 'tess_120': TESS_120_SCRIPT, 'tess_ffi': TESS_FFI_SCRIPT}[source]
    rows = []
    for sector in sectors:
        url = script_url.format(sector=sector)
        try:
            script = fetch(url, os.path.join(cache_dir, 'scripts', os.path.basename(url)))
        except subprocess.CalledProcessError:
            continue
        for line in open(script):
            urls = re.findall(r"https://\S+?\.fits", line)
            if urls:
                name = os.path.basename(urls[0])
                match = re.search(r'_(\d{16})-s' if source == 'tess_ffi' else r'-(\d{16})-', name)
                if match:
                    rows.append({'source': source, 'mission': 'TESS', 'tic': int(match.group(1)),
                                 'object_id': f"TIC {int(match.group(1))}", 'label': f"s{sector:03d}",
                                 'url': urls[0], 'file': name})
    return pd.DataFrame(rows)


def kepler_candidates(source, cache_dir):
    if source == 'kepler_sc':
        table = tap(MAST_CAOM_TAP, "select distinct target_name from dbo.ObsPointing where obs_collection='Kepler' "
                                   "and t_exptime < 100", os.path.join(cache_dir, 'catalogs', 'kepler_sc_targets.csv'))
        kics = sorted(ids(table['target_name']))
    else:
        table = tap(EXOPLANET_ARCHIVE_TAP, 'select distinct kepid from keplerstellar',
                    os.path.join(cache_dir, 'catalogs', 'kepler_stellar_kepids.csv'))
        kics = sorted(table['kepid'].astype(int))
    return pd.DataFrame({'source': source, 'mission': 'Kepler', 'kic': kics,
                         'object_id': [f"KIC {k}" for k in kics], 'label': '', 'url': '', 'file': ''})


def ngts_candidates(cache_dir, max_mag=NGTS_MAX_MAG):
    table = tap(ESO_CATALOGUE_TAP, f"select SOURCE_ID, RA_NGTS, DEC_NGTS, NGTS_MAG, GAIA_DR2_ID from "
                                   f"safcat.NGTS_SOURCE_CAT_V2 where NGTS_MAG < {max_mag}",
                os.path.join(cache_dir, 'catalogs', f'ngts_dr2_sources_mag{max_mag}.csv'), {'MAXREC': 2000000})
    # 19-digit identifiers: parsed as exact integers (float64 keeps only ~16 digits)
    table['gaia_dr2'] = [int(v) if v.isdigit() else -1 for v in table['GAIA_DR2_ID'].astype(str).str.strip()]
    return pd.DataFrame({'source': 'ngts', 'mission': 'NGTS', 'object_id': table['SOURCE_ID'], 'label': 'dr2',
                         'ra': table['RA_NGTS'], 'dec': table['DEC_NGTS'], 'mag': table['NGTS_MAG'],
                         'gaia_dr2': table['gaia_dr2'], 'url': '', 'file': ''})


def gaia_eclipsing_and_parameters(dr2_ids, cache_dir, chunk=400):
    """Gaia DR3 eclipsing binaries and GSP-Phot radius/logg of the DR3 counterparts of ``dr2_ids``."""
    dr2_ids = sorted({int(i) for i in dr2_ids if int(i) > 0})
    eclipsing, parameters = set(), {}
    for start in range(0, len(dr2_ids), chunk):
        part = dr2_ids[start:start + chunk]
        listed = ','.join(str(i) for i in part)
        query = ("select n.dr2_source_id, e.source_id as eb, a.radius_gspphot, a.logg_gspphot "
                 "from gaiadr3.dr2_neighbourhood as n "
                 "left join gaiadr3.vari_eclipsing_binary as e on e.source_id = n.dr3_source_id "
                 "left join gaiadr3.astrophysical_parameters as a on a.source_id = n.dr3_source_id "
                 f"where n.dr2_source_id in ({listed}) and n.dr2_source_id = n.dr3_source_id")
        table = tap(GAIA_TAP, query, os.path.join(cache_dir, 'catalogs', 'gaia', f'gaia_{start:07d}_{len(part)}.csv'))
        eclipsing |= set(table.loc[table['eb'].notna(), 'dr2_source_id'].astype(int))
        for row in table.itertuples():
            parameters[int(row.dr2_source_id)] = (row.radius_gspphot, row.logg_gspphot)
    return eclipsing, parameters


def select(table, excluded, count, rng, cache_dir=None, gaia_check=False):
    """
    Random ``count`` stars of ``table`` not excluded (one file per star). Surveys without TIC/KIC identifiers (NGTS)
    are matched by sky position with the TOIs and confirmed planets; with ``gaia_check`` also with the Gaia DR3
    eclipsing binaries and GSP-Phot radius/logg through the DR2 identifiers of the catalogue (the ESO NGTS DR2
    catalogue stores them rounded for about 80 % of the stars, so this check is partial and off by default).
    """
    if len(table) == 0 or count <= 0:
        return table.head(0)
    keep = np.ones(len(table), bool)
    if 'tic' in table:
        keep &= ~table['tic'].isin(excluded['tic']).to_numpy()
    if 'kic' in table:
        keep &= ~table['kic'].isin(excluded['kic']).to_numpy()
    table = table.loc[keep].sample(frac=1, random_state=int(rng.integers(2 ** 31))).drop_duplicates('object_id')
    if 'ra' in table:   # surveys without catalogue identifiers: sky match, then Gaia eclipsing binaries
        table = table.head(count * 3)
        table = table.loc[~near_any(table['ra'], table['dec'], excluded['sky'])]
        eclipsing, parameters = gaia_eclipsing_and_parameters(table['gaia_dr2'], cache_dir) if gaia_check \
            else (set(), {})
        table = table.loc[~table['gaia_dr2'].isin(eclipsing)].copy()
        table['star_radius'] = [parameters.get(int(g), (np.nan, np.nan))[0] for g in table['gaia_dr2']]
        table['star_logg'] = [parameters.get(int(g), (np.nan, np.nan))[1] for g in table['gaia_dr2']]
    return table.head(count).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------------------
# Downloads and readers
# ------------------------------------------------------------------------------------------------------------------

def download(row, sources_dir, rng_seed):
    """Downloads the file of ``row`` (choosing a random Kepler quarter / month) and returns (path, label)."""
    source = row['source']
    if source.startswith('tess'):
        return fetch(row['url'], os.path.join(sources_dir, source, row['file'])), row['label']
    if source.startswith('kepler'):
        kic = int(row['kic'])
        directory = KEPLER_DIR.format(prefix=f"{kic:09d}"[:4], kic=kic)
        listing = subprocess.run(['curl', '-s', '-f', '-L', '--retry', '3', '-m', '120', directory],
                                 capture_output=True, text=True, check=True).stdout
        suffix = '_slc.fits' if source == 'kepler_sc' else '_llc.fits'
        files = sorted(set(re.findall(rf'kplr\d+-\d+{suffix}', listing)))
        if not files:
            raise FileNotFoundError(f"no {suffix} files for KIC {kic}")
        name = files[np.random.default_rng([rng_seed, kic]).integers(len(files))]
        return fetch(directory + name, os.path.join(sources_dir, source, name)), name.split('-')[1].split('_')[0]
    if source == 'ngts':
        name = re.sub(r'[^A-Za-z0-9.+-]', '_', row['object_id']) + '.csv'
        query = f"select HJD, SYSFLUX, FLAG from safcat.NGTS_LC_V2 where SOURCE_ID = '{row['object_id']}'"
        fields = {'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'csv', 'QUERY': query, 'MAXREC': 5000000}
        return fetch(ESO_CATALOGUE_TAP, os.path.join(sources_dir, source, name), data=fields), row['label']
    raise ValueError(source)


def read(row, path):
    """(time, flux, radius, logg) of a downloaded file."""
    source = row['source']
    if source == 'ngts':
        table = pd.read_csv(path)
        table = table.loc[table['FLAG'] == 0]
        time, flux = prepare_light_curve(table['HJD'].to_numpy(), table['SYSFLUX'].to_numpy())
        return time, flux, row.get('star_radius'), row.get('star_logg')
    from astropy.io import fits
    with fits.open(path, memmap=False) as hdus:
        header, data = hdus[0].header, hdus[1].data
        quality = data['SAP_QUALITY'] if 'SAP_QUALITY' in data.columns.names else data['QUALITY']
        bitmask = KEPLER_QUALITY_BITMASK if source.startswith('kepler') else TESS_QUALITY_BITMASK
        time, flux = prepare_light_curve(data['TIME'], data['PDCSAP_FLUX'], quality, bitmask)
        return time, flux, header.get('RADIUS'), header.get('LOGG')

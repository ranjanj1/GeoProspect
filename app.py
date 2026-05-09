# ─────────────────────────────────────────────────────────────────────────────
# GeoProspect EDA Dashboard  |  run: python app.py  →  http://localhost:8050
# Uses go.Scattergeo — no external tiles, no WebGL, works offline
# ─────────────────────────────────────────────────────────────────────────────
import warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde, binned_statistic_2d
from scipy.spatial import cKDTree
import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc

# ─── THEME HELPERS (called per-callback with theme='dark'|'light') ────────────
THEMES = {
    'dark':  dict(
        bootstrap  = dbc.themes.DARKLY,
        plotly     = 'plotly_dark',
        paper_bg   = '#222',
        land       = '#2a2a2a',
        ocean      = '#1a1a1a',
        geo_bg     = '#1e1e1e',
        coast      = '#666',
        legend_bg  = 'rgba(30,30,30,0.75)',
    ),
    'light': dict(
        bootstrap  = dbc.themes.FLATLY,
        plotly     = 'plotly_white',
        paper_bg   = 'white',
        land       = '#eae6df',
        ocean      = '#c9ddf0',
        geo_bg     = 'white',
        coast      = '#888',
        legend_bg  = 'rgba(255,255,255,0.85)',
    ),
}

def _th(theme):
    return THEMES.get(theme, THEMES['light'])

def _geo_base(theme):
    t = _th(theme)
    return dict(
        scope='north america',
        lonaxis=dict(range=[LON_MIN, LON_MAX]),
        lataxis=dict(range=[LAT_MIN, LAT_MAX]),
        showland=True,       landcolor=t['land'],
        showocean=True,      oceancolor=t['ocean'],
        showlakes=True,      lakecolor=t['ocean'],
        showcoastlines=True, coastlinecolor=t['coast'],
        showcountries=True,  countrycolor=t['coast'],
        showsubunits=True,   subunitcolor=t['coast'],
        bgcolor=t['geo_bg'],
        resolution=50,
        projection_type='mercator',
    )

# ─── CONSTANTS ────────────────────────────────────────────────────────────────
DATA    = Path('data')
LON_MIN, LON_MAX = -125, -102
LAT_MIN, LAT_MAX = 31, 49

AGE_COLORS = {
    'Holocene (latest Quat + historic)': '#e41a1c',
    'Late Quaternary':                   '#ff7f00',
    'Middle and late Quaternary':        '#fdae61',
    'Undifferentiated Quaternary':       '#7fbfda',
    'Other':                             '#888888',
}
# Maps display category → regex to match against the 'age' column
AGE_REGEX = {
    'Holocene (latest Quat + historic)': r'latest Quaternary|historic',
    'Late Quaternary':                   r'^late Quaternary$',
    'Middle and late Quaternary':        r'middle and late',
    'Undifferentiated Quaternary':       r'undifferentiated',
    'Other':                             None,
}
SITE_COLORS = {
    'operating-power-plant':  '#e41a1c',
    'developing-power-plant': '#ff7f00',
    'low-temp-hydrothermal':  '#4daf4a',
}

# ─── GEO LAYOUT (shared by all map figures) ──────────────────────────────────
def _geo(fig, height=530, title='', theme='light'):
    t = _th(theme)
    fig.update_layout(
        template=t['plotly'],
        paper_bgcolor=t['paper_bg'],
        height=height,
        margin=dict(l=0, r=0, t=32 if title else 8, b=0),
        geo=_geo_base(theme),
        legend=dict(bgcolor=t['legend_bg'], font_size=11),
        title=dict(text=title, font_size=13) if title else None,
    )
    return fig

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
print("Loading datasets...", flush=True)

hf = (pd.read_csv(DATA / 'heat/staging.smu_hf_view_materialized.csv',
       usecols=['latitude','longitude','heat_flow','quality_code','state','tect_prov'])
      .dropna(subset=['heat_flow','latitude','longitude'])
      .query("quality_code in ['A','G','C','B'] and 0 < heat_flow < 500")
      .rename(columns={'longitude':'lon','latitude':'lat'})
      .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
      .reset_index(drop=True))

bht = (pd.read_csv(DATA / 'heat/staging.smu_bht_view_materialized.csv',
        usecols=['latitude','longitude','well_ave_hf','quality','state'])
       .dropna(subset=['well_ave_hf','latitude','longitude'])
       .query("quality != 'BHT-X' and 0 < well_ave_hf < 500")
       .rename(columns={'longitude':'lon','latitude':'lat'})
       .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
       .reset_index(drop=True))

grav = (pd.read_csv(DATA / 'gravity-geotiff/bouguer.xyz',
         sep=r'\s+', header=None, names=['lon','lat','mgal'])
        .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
        .reset_index(drop=True))

mag = (pd.read_csv(DATA / 'Faults/magnetic.xyz',
        sep=r'\s+', header=None, names=['lon','lat','nT'])
       .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
       .iloc[::4].reset_index(drop=True))

faults = (gpd.read_file(DATA / 'Faults/Qfaults_GIS/SHP/Qfaults_US_Database.shp')
          .cx[LON_MIN:LON_MAX, LAT_MIN:LAT_MAX].copy())
_ac = next((c for c in faults.columns if 'age' in c.lower()), None)
if _ac:
    faults = faults.rename(columns={_ac: 'age'})
    faults['age_cat'] = 'Other'
    for cat, regex in AGE_REGEX.items():
        if regex is None:
            continue
        faults.loc[faults['age'].astype(str).str.contains(
            regex, case=False, na=False, regex=True), 'age_cat'] = cat
else:
    faults['age_cat'] = 'Other'

sites = (pd.read_csv(DATA / 'known_sites/known_geothermal_sites.csv')
         .query(f"{LON_MIN}<=lon<={LON_MAX} and {LAT_MIN}<=lat<={LAT_MAX}")
         .reset_index(drop=True))

print(f"HF={len(hf):,}  BHT={len(bht):,}  Grav={len(grav):,}  "
      f"Mag={len(mag):,}  Faults={len(faults):,}  Sites={len(sites):,}", flush=True)

_scored_path = DATA / 'processed' / 'scored_grid.parquet'
if _scored_path.exists():
    scored_grid = pd.read_parquet(_scored_path)
    print(f"Scored grid: {len(scored_grid):,} cells loaded", flush=True)
else:
    scored_grid = None
    print("No scored_grid.parquet found — run train.py first", flush=True)

_cnn_path = DATA / 'processed' / 'scored_grid_cnn.parquet'
if _cnn_path.exists() and scored_grid is not None:
    _cnn = pd.read_parquet(_cnn_path)[['lon', 'lat', 'cnn_score']]
    scored_grid = scored_grid.merge(_cnn, on=['lon', 'lat'], how='left')
    scored_grid['ensemble_score'] = (scored_grid['score'] + scored_grid['cnn_score'].fillna(0)) / 2
    print("CNN scores merged into scored_grid", flush=True)

_feat_path = DATA / 'processed' / 'feature_matrix.parquet'
if _feat_path.exists():
    feat_grid = pd.read_parquet(_feat_path)
    print(f"Feature matrix: {len(feat_grid):,} cells loaded", flush=True)
else:
    feat_grid = None
    print("No feature_matrix.parquet found — run feature_engineering.py first", flush=True)

FEAT_COLS = [
    'hf_mean', 'hf_max', 'hf_n',
    'bht_mean',
    'gravity_mean', 'magnetics_mean',
    'fault_length_total', 'fault_length_holocene',
    'dist_nearest_fault', 'dist_nearest_holocene',
]
FEAT_LABELS = {
    'hf_mean':               'Heat Flow mean (mW/m²)',
    'hf_max':                'Heat Flow max (mW/m²)',
    'hf_n':                  'Heat Flow sample count',
    'bht_mean':              'BHT mean (mW/m²)',
    'gravity_mean':          'Bouguer Gravity (mGal)',
    'magnetics_mean':        'Magnetic Anomaly (nT)',
    'fault_length_total':    'Fault length total (km)',
    'fault_length_holocene': 'Fault length Holocene (km)',
    'dist_nearest_fault':    'Distance to nearest fault (km)',
    'dist_nearest_holocene': 'Distance to nearest Holocene fault (km)',
}

# ─── PRECOMPUTE: GRIDDED GRAVITY + MAGNETICS ─────────────────────────────────
print("Gridding gravity & magnetics...", flush=True)

def _grid_disp(lons, lats, vals, nx=100, ny=75):
    stat, le, ae, _ = binned_statistic_2d(lons, lats, vals, statistic='mean', bins=[nx, ny])
    lc = (le[:-1]+le[1:])/2
    ac = (ae[:-1]+ae[1:])/2
    LG, AG = np.meshgrid(lc, ac)
    mask = ~np.isnan(stat.T)
    return pd.DataFrame({'lon': LG[mask], 'lat': AG[mask], 'val': stat.T[mask]})

grav_grid = _grid_disp(grav['lon'], grav['lat'], grav['mgal'])
mag_grid  = _grid_disp(mag['lon'],  mag['lat'],  mag['nT'], nx=120, ny=90)

# ─── PRECOMPUTE: FAULT TRACES (cached) ───────────────────────────────────────
_fault_cache: dict = {}

def fault_traces(selected_ages):
    key = tuple(sorted(selected_ages))
    if key in _fault_cache:
        return _fault_cache[key]
    traces = []
    for age in selected_ages:
        color = AGE_COLORS.get(age, '#888')
        sub   = faults[faults['age_cat'] == age]
        lons, lats = [], []
        for geom in sub.geometry:
            if geom is None: continue
            parts = [geom] if geom.geom_type == 'LineString' else list(geom.geoms)
            for p in parts:
                x, y = p.xy
                lons += list(x) + [None]
                lats += list(y) + [None]
        if lons:
            traces.append(go.Scattergeo(
                lon=lons, lat=lats, mode='lines',
                line=dict(color=color, width=0.8),
                name=age, hoverinfo='name',
            ))
    _fault_cache[key] = traces
    return traces

# ─── PRECOMPUTE: KDE DATA ────────────────────────────────────────────────────
print("Precomputing KDE data...", flush=True)
_gt = cKDTree(grav[['lon','lat']].values)
_mt = cKDTree(mag[['lon','lat']].values)
_ht = cKDTree(hf[['lon','lat']].values)

sites_feat = sites.copy()
sites_feat['gravity']   = grav['mgal'].values[_gt.query(sites[['lon','lat']].values)[1]]
sites_feat['magnetics'] = mag['nT'].values[_mt.query(sites[['lon','lat']].values)[1]]
sites_feat['heat_flow'] = hf['heat_flow'].values[_ht.query(sites[['lon','lat']].values)[1]]

np.random.seed(42)
_rp = np.c_[np.random.uniform(LON_MIN, LON_MAX, 5000),
            np.random.uniform(LAT_MIN, LAT_MAX, 5000)]
rand_feat = pd.DataFrame({
    'gravity':   grav['mgal'].values[_gt.query(_rp)[1]],
    'magnetics': mag['nT'].values[_mt.query(_rp)[1]],
    'heat_flow': hf['heat_flow'].values[_ht.query(_rp)[1]],
})

# ─── PRECOMPUTE: COVERAGE GRID ───────────────────────────────────────────────
RES = 0.2
_lb = np.arange(LON_MIN, LON_MAX+RES, RES)
_ab = np.arange(LAT_MIN, LAT_MAX+RES, RES)
_lc = (_lb[:-1]+_lb[1:])/2
_ac2 = (_ab[:-1]+_ab[1:])/2

def _gc(lons, lats):
    H, _, _ = np.histogram2d(np.asarray(lons), np.asarray(lats), bins=[_lb, _ab])
    return H.T

_cov = {
    'Equilibrium HF':  _gc(hf['lon'],    hf['lat']),
    'BHT':             _gc(bht['lon'],   bht['lat']),
    'Gravity':         np.log1p(_gc(grav['lon'], grav['lat'])),
    'Known Sites':     _gc(sites['lon'], sites['lat']),
}

# ─── HELPERS ─────────────────────────────────────────────────────────────────
def _hex_rgba(h, a):
    h = h.lstrip('#')
    return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{a})"

def _stat_row(k, v):
    return html.Tr([
        html.Td(k, style={'opacity':'0.6','paddingRight':'10px'}),
        html.Td(v, style={'fontWeight':'600'}),
    ])

def _stat_table(rows):
    return html.Table(html.Tbody([_stat_row(k,v) for k,v in rows]),
                      style={'fontSize':'0.83rem','width':'100%'})

def _ctrl(title, body):
    return dbc.Card([
        dbc.CardHeader(title, style={'fontSize':'0.88rem','padding':'5px 9px'}),
        dbc.CardBody(body,    style={'padding':'7px 9px'}),
    ], className='mb-2', style={'fontSize':'0.84rem'})

# ─── APP ──────────────────────────────────────────────────────────────────────
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY],
                title='GeoProspect')
app.config.suppress_callback_exceptions = True

app.layout = dbc.Container(fluid=True, children=[

    # Theme store + dynamic Bootstrap CSS link
    dcc.Store(id='theme-store', data='light', storage_type='session'),
    html.Link(id='bootstrap-css', rel='stylesheet', href=dbc.themes.FLATLY),

    dbc.Row(className='mt-2 mb-1 align-items-center', children=[
        dbc.Col(html.H4('🌋 GeoProspect', className='mb-0'), width='auto'),
        dbc.Col(html.Small(
            f"HF {len(hf):,} · BHT {len(bht):,} · Gravity {len(grav):,} · "
            f"Mag {len(mag):,} · Faults {len(faults):,} · Sites {len(sites):,}",
            className='text-muted'), width='auto'),
        dbc.Col(dbc.Switch(id='theme-toggle', label='Dark mode',
                           value=False, className='mb-0'),
                width='auto', className='ms-auto'),
    ]),

    dbc.Tabs(id='tabs', active_tab='tab-hf', children=[

        # ── 1 HEAT FLOW ───────────────────────────────────────────────────
        dbc.Tab(label='Heat Flow', tab_id='tab-hf', children=[dbc.Row(className='mt-2', children=[
            dbc.Col(width=3, children=[
                _ctrl('Quality', dcc.Checklist(
                    id='hf-quality', options=['A','G','C','B'], value=['A','G','C','B'],
                    inputStyle={'marginRight':'6px'}, labelStyle={'display':'block','marginBottom':'3px'},
                )),
                _ctrl('Range (mW/m²)', dcc.RangeSlider(
                    id='hf-range', min=0, max=400, step=10, value=[0,400],
                    marks={0:'0',100:'100',200:'200',400:'400'},
                )),
                html.Div(id='hf-stats'),
            ]),
            dbc.Col(width=9, children=[
                dcc.Graph(id='hf-map'),
                dcc.Graph(id='hf-hist', style={'height':'250px'}),
            ]),
        ])]),

        # ── 2 BHT ─────────────────────────────────────────────────────────
        dbc.Tab(label='BHT', tab_id='tab-bht', children=[dbc.Row(className='mt-2', children=[
            dbc.Col(width=3, children=[
                _ctrl('Range (mW/m²)', dcc.RangeSlider(
                    id='bht-range', min=0, max=400, step=10, value=[0,400],
                    marks={0:'0',200:'200',400:'400'},
                )),
                html.Div(id='bht-stats'),
            ]),
            dbc.Col(width=9, children=[
                dcc.Graph(id='bht-map'),
                dcc.Graph(id='bht-hist', style={'height':'250px'}),
            ]),
        ])]),

        # ── 3 GRAVITY ─────────────────────────────────────────────────────
        dbc.Tab(label='Gravity', tab_id='tab-grav', children=[dbc.Row(className='mt-2', children=[
            dbc.Col(width=3, children=[
                _ctrl('Color range (mGal)', dcc.RangeSlider(
                    id='grav-range', min=-350, max=100, step=10, value=[-250,100],
                    marks={-350:'-350',-150:'-150',0:'0',100:'100'},
                )),
                html.Div(id='grav-stats'),
            ]),
            dbc.Col(width=9, children=[
                dcc.Graph(id='grav-map'),
                dcc.Graph(id='grav-hist', style={'height':'250px'}),
            ]),
        ])]),

        # ── 4 MAGNETICS ───────────────────────────────────────────────────
        dbc.Tab(label='Magnetics', tab_id='tab-mag', children=[dbc.Row(className='mt-2', children=[
            dbc.Col(width=3, children=[
                _ctrl('Color range (nT)', dcc.RangeSlider(
                    id='mag-range', min=-1600, max=2700, step=100, value=[-500,500],
                    marks={-1600:'-1600',0:'0',2700:'2700'},
                )),
                html.Div(id='mag-stats'),
            ]),
            dbc.Col(width=9, children=[
                dcc.Graph(id='mag-map'),
                dcc.Graph(id='mag-hist', style={'height':'250px'}),
            ]),
        ])]),

        # ── 5 FAULTS ──────────────────────────────────────────────────────
        dbc.Tab(label='Faults', tab_id='tab-faults', children=[dbc.Row(className='mt-2', children=[
            dbc.Col(width=3, children=[
                _ctrl('Age categories', dcc.Checklist(
                    id='fault-ages', options=list(AGE_COLORS.keys()),
                    value=list(AGE_COLORS.keys()),
                    inputStyle={'marginRight':'6px'}, labelStyle={'display':'block','marginBottom':'3px'},
                )),
                html.Div(id='fault-stats'),
            ]),
            dbc.Col(width=9, children=[dcc.Graph(id='fault-map')]),
        ])]),

        # ── 6 KNOWN SITES ─────────────────────────────────────────────────
        dbc.Tab(label='Known Sites', tab_id='tab-sites', children=[dbc.Row(className='mt-2', children=[
            dbc.Col(width=3, children=[
                _ctrl('Type', dcc.Checklist(
                    id='sites-types', options=list(SITE_COLORS.keys()),
                    value=list(SITE_COLORS.keys()),
                    inputStyle={'marginRight':'6px'}, labelStyle={'display':'block','marginBottom':'3px'},
                )),
                html.Div(id='sites-stats'),
            ]),
            dbc.Col(width=9, children=[
                dcc.Graph(id='sites-map'),
                dcc.Graph(id='sites-bar', style={'height':'250px'}),
            ]),
        ])]),

        # ── 7 OVERLAY ─────────────────────────────────────────────────────
        dbc.Tab(label='Overlay', tab_id='tab-overlay', children=[dbc.Row(className='mt-2', children=[
            dbc.Col(width=2, children=[
                _ctrl('Layers', dcc.Checklist(
                    id='overlay-layers',
                    options=[
                        {'label': 'Heat Flow',   'value': 'hf'},
                        {'label': 'BHT',         'value': 'bht'},
                        {'label': 'Gravity',     'value': 'grav'},
                        {'label': 'Magnetics',   'value': 'mag'},
                        {'label': 'Faults',      'value': 'faults'},
                        {'label': 'Known Sites', 'value': 'sites'},
                    ],
                    value=['hf', 'faults', 'sites'],
                    inputStyle={'marginRight':'6px'}, labelStyle={'display':'block','marginBottom':'6px'},
                )),
                html.Small('Toggle layers via the legend too.', className='text-muted'),
            ]),
            dbc.Col(width=10, children=[dcc.Graph(id='overlay-map', style={'height':'620px'})]),
        ])]),

        # ── 8 KDE ANALYSIS ────────────────────────────────────────────────
        dbc.Tab(label='KDE Analysis', tab_id='tab-kde', children=[dbc.Row(className='mt-2', children=[
            dbc.Col(width=12, children=[
                html.P('Red = known geothermal sites · Blue = random WUS background. '
                       'Separation = predictive signal.',
                       className='text-muted mb-2', style={'fontSize':'0.84rem'}),
                dcc.Graph(id='kde-plot', style={'height':'440px'}),
            ]),
        ])]),

        # ── 9 COVERAGE ────────────────────────────────────────────────────
        dbc.Tab(label='Coverage', tab_id='tab-cov', children=[dbc.Row(className='mt-2', children=[
            dbc.Col(width=3, children=[
                _ctrl('Layer', dcc.RadioItems(
                    id='cov-layer', options=list(_cov.keys()), value='Equilibrium HF',
                    inputStyle={'marginRight':'6px'}, labelStyle={'display':'block','marginBottom':'6px'},
                )),
                html.Small('0.2° grid cells. Brighter = more data.', className='text-muted'),
            ]),
            dbc.Col(width=9, children=[dcc.Graph(id='cov-map')]),
        ])]),

        # ── 10 CORRELATION ────────────────────────────────────────────────
        dbc.Tab(label='Correlation', tab_id='tab-corr', children=[dbc.Row(className='mt-2', children=[
            dbc.Col(width=12, children=[dcc.Graph(id='corr-plot', style={'height':'500px'})]),
        ])]),

        # ── 11 FEATURE GRID ───────────────────────────────────────────────
        dbc.Tab(label='Feature Grid', tab_id='tab-feat', children=[dbc.Row(className='mt-2', children=[
            dbc.Col(width=3, children=[
                _ctrl('Feature', dcc.Dropdown(
                    id='feat-select',
                    options=[{'label': FEAT_LABELS[f], 'value': f} for f in FEAT_COLS],
                    value='hf_mean', clearable=False,
                    style={'color':'#111'},
                )),
                _ctrl('Options', dcc.Checklist(
                    id='feat-options',
                    options=[{'label': 'Show known sites', 'value': 'sites'},
                             {'label': 'Labeled cells only', 'value': 'pos'}],
                    value=['sites'],
                    inputStyle={'marginRight':'6px'}, labelStyle={'display':'block','marginBottom':'6px'},
                )),
                html.Div(id='feat-stats'),
            ]),
            dbc.Col(width=9, children=[
                dcc.Graph(id='feat-map', style={'height':'520px'}),
                dcc.Graph(id='feat-hist', style={'height':'220px'}),
            ]),
        ])]),

        # ── 12 PREDICTIONS ─────────────────────────────────────────────────
        dbc.Tab(label='Predictions', tab_id='tab-pred', children=[
            # Controls row (horizontal, above map)
            dbc.Row(className='mt-2 mb-1 align-items-center g-2', children=[
                dbc.Col(width=2, children=[
                    dbc.Card(dbc.CardBody([
                        html.Small('Model', className='text-muted'),
                        dcc.RadioItems(
                            id='pred-model',
                            options=[
                                {'label': ' XGBoost', 'value': 'score'},
                                {'label': ' CNN',     'value': 'cnn_score'},
                                {'label': ' Ensemble','value': 'ensemble_score'},
                            ],
                            value='score',
                            inputStyle={'marginRight':'5px'},
                            labelStyle={'display':'block','marginBottom':'4px','fontSize':'0.85rem'},
                        ),
                    ], style={'padding':'6px 10px'}), className='mb-0'),
                ]),
                dbc.Col(width=3, children=[
                    dbc.Card(dbc.CardBody([
                        html.Small('Score threshold', className='text-muted'),
                        dcc.Slider(id='pred-thresh', min=0, max=0.15, step=0.005, value=0.05,
                                   marks={0:'0', 0.05:'0.05', 0.10:'0.10', 0.15:'0.15'},
                                   tooltip={'placement':'bottom'}),
                    ], style={'padding':'6px 10px'}), className='mb-0'),
                ]),
                dbc.Col(width=3, children=[
                    dbc.Card(dbc.CardBody([
                        dcc.Checklist(
                            id='pred-filters',
                            options=[
                                {'label': ' Novel only (>50 km from known)', 'value': 'novel'},
                                {'label': ' Show known sites',               'value': 'sites'},
                            ],
                            value=['novel', 'sites'],
                            inputStyle={'marginRight':'6px'},
                            labelStyle={'display':'block','marginBottom':'4px','fontSize':'0.85rem'},
                        ),
                    ], style={'padding':'6px 10px'}), className='mb-0'),
                ]),
                dbc.Col(width=6, children=[html.Div(id='pred-stats')]),
            ]),
            # Full-width map
            dbc.Row([
                dbc.Col(width=12, children=[
                    dcc.Graph(id='pred-map', style={'height':'640px'}),
                    html.Div(id='pred-table', style={'fontSize':'0.82rem','paddingTop':'6px'}),
                ]),
            ]),
        ]),

    ]),
])

# ─── CALLBACKS ───────────────────────────────────────────────────────────────

# Swap Bootstrap CSS instantly (no server round-trip)
app.clientside_callback(
    """function(dark) {
        return dark
            ? '%s'
            : '%s';
    }""" % (dbc.themes.DARKLY, dbc.themes.FLATLY),
    Output('bootstrap-css', 'href'),
    Input('theme-toggle', 'value'),
)

@app.callback(Output('theme-store','data'), Input('theme-toggle','value'))
def cb_theme(dark):
    return 'dark' if dark else 'light'


@app.callback(
    Output('hf-map','figure'), Output('hf-hist','figure'), Output('hf-stats','children'),
    Input('hf-quality','value'), Input('hf-range','value'),
    Input('theme-store','data'),
)
def cb_hf(quality, rng, theme):
    d = hf[hf['quality_code'].isin(quality or []) & hf['heat_flow'].between(*rng)]
    fig = go.Figure(go.Scattergeo(
        lat=d['lat'], lon=d['lon'], mode='markers',
        marker=dict(color=d['heat_flow'], colorscale='RdYlBu_r',
                    cmin=30, cmax=200, size=4, opacity=0.75,
                    colorbar=dict(title='mW/m²', thickness=14)),
        text=d.apply(lambda r: f"{r['heat_flow']:.0f} mW/m² | {r.get('quality_code','')} | {r.get('state','')}", axis=1),
        hoverinfo='text', name='Heat Flow',
    ))
    _geo(fig, theme=theme, title=f'Equilibrium Heat Flow  (n={len(d):,})')

    h = go.Figure(go.Histogram(x=d['heat_flow'], nbinsx=60, marker_color='steelblue', opacity=0.85))
    h.add_vline(x=d['heat_flow'].mean(), line_dash='dash', line_color='red',
                annotation_text=f"mean {d['heat_flow'].mean():.0f}")
    h.update_layout(template=_th(theme)['plotly'], height=250, showlegend=False,
                    xaxis_title='mW/m²', yaxis_title='Count',
                    margin=dict(l=40,r=10,t=8,b=40))

    s = _stat_table([('n',f"{len(d):,}"),('min',f"{d['heat_flow'].min():.1f}"),
                     ('mean',f"{d['heat_flow'].mean():.1f}"),
                     ('median',f"{d['heat_flow'].median():.1f}"),
                     ('max',f"{d['heat_flow'].max():.1f}"),
                     ('std',f"{d['heat_flow'].std():.1f}")])
    return fig, h, _ctrl('Stats', s)


@app.callback(
    Output('bht-map','figure'), Output('bht-hist','figure'), Output('bht-stats','children'),
    Input('bht-range','value'), Input('theme-store','data'),
)
def cb_bht(rng, theme):
    d = bht[bht['well_ave_hf'].between(*rng)]
    fig = go.Figure(go.Scattergeo(
        lat=d['lat'], lon=d['lon'], mode='markers',
        marker=dict(color=d['well_ave_hf'], colorscale='RdYlBu_r',
                    cmin=30, cmax=200, size=3, opacity=0.6,
                    colorbar=dict(title='mW/m²', thickness=14)),
        text=d['well_ave_hf'].round(0).astype(str)+' mW/m²',
        hoverinfo='text', name='BHT',
    ))
    _geo(fig, theme=theme, title=f'BHT Heat Flow  (n={len(d):,})')

    h = go.Figure(go.Histogram(x=d['well_ave_hf'], nbinsx=60,
                               marker_color='mediumseagreen', opacity=0.85))
    h.add_vline(x=d['well_ave_hf'].mean(), line_dash='dash', line_color='red',
                annotation_text=f"mean {d['well_ave_hf'].mean():.0f}")
    h.update_layout(template=_th(theme)['plotly'], height=250, showlegend=False,
                    xaxis_title='mW/m²', yaxis_title='Count',
                    margin=dict(l=40,r=10,t=8,b=40))

    s = _stat_table([('n',f"{len(d):,}"),('mean',f"{d['well_ave_hf'].mean():.1f}"),
                     ('median',f"{d['well_ave_hf'].median():.1f}"),
                     ('max',f"{d['well_ave_hf'].max():.1f}")])
    return fig, h, _ctrl('Stats', s)


@app.callback(
    Output('grav-map','figure'), Output('grav-hist','figure'), Output('grav-stats','children'),
    Input('grav-range','value'), Input('theme-store','data'),
)
def cb_gravity(rng, theme):
    fig = go.Figure(go.Scattergeo(
        lat=grav_grid['lat'], lon=grav_grid['lon'], mode='markers',
        marker=dict(color=grav_grid['val'], colorscale='RdBu',
                    cmin=rng[0], cmax=rng[1], size=4, opacity=0.7,
                    colorbar=dict(title='mGal', thickness=14)),
        hoverinfo='skip', name='Gravity',
    ))
    _geo(fig, theme=theme, title=f'Bouguer Gravity  ({len(grav):,} pts → {len(grav_grid):,} grid cells)')

    h = go.Figure(go.Histogram(x=grav['mgal'], nbinsx=80, marker_color='#5BA3C9', opacity=0.85))
    h.add_vline(x=0, line_color='white', opacity=0.3)
    h.add_vline(x=grav['mgal'].mean(), line_dash='dash', line_color='red',
                annotation_text=f"mean {grav['mgal'].mean():.0f}")
    h.update_layout(template=_th(theme)['plotly'], height=250, showlegend=False,
                    xaxis_title='mGal', yaxis_title='Count',
                    margin=dict(l=40,r=10,t=8,b=40))

    s = _stat_table([('n',f"{len(grav):,}"),('min',f"{grav['mgal'].min():.1f}"),
                     ('mean',f"{grav['mgal'].mean():.1f}"),
                     ('max',f"{grav['mgal'].max():.1f}")])
    return fig, h, _ctrl('Stats', s)


@app.callback(
    Output('mag-map','figure'), Output('mag-hist','figure'), Output('mag-stats','children'),
    Input('mag-range','value'), Input('theme-store','data'),
)
def cb_magnetics(rng, theme):
    fig = go.Figure(go.Scattergeo(
        lat=mag_grid['lat'], lon=mag_grid['lon'], mode='markers',
        marker=dict(color=mag_grid['val'], colorscale='RdBu_r',
                    cmin=rng[0], cmax=rng[1], size=4, opacity=0.7,
                    colorbar=dict(title='nT', thickness=14)),
        hoverinfo='skip', name='Magnetics',
    ))
    _geo(fig, theme=theme, title=f'Magnetic Anomaly  ({len(mag):,} pts → {len(mag_grid):,} grid cells, ×4 sub)')

    h = go.Figure(go.Histogram(x=mag['nT'], nbinsx=100, marker_color='orchid', opacity=0.85))
    h.add_vline(x=0, line_color='white', opacity=0.3)
    h.add_vline(x=mag['nT'].mean(), line_dash='dash', line_color='red',
                annotation_text=f"mean {mag['nT'].mean():.0f}")
    h.update_layout(template=_th(theme)['plotly'], height=250, showlegend=False,
                    xaxis_title='nT', yaxis_title='Count',
                    margin=dict(l=40,r=10,t=8,b=40))

    s = _stat_table([('n (×4 sub)',f"{len(mag):,}"),('min',f"{mag['nT'].min():.0f}"),
                     ('mean',f"{mag['nT'].mean():.0f}"),('max',f"{mag['nT'].max():.0f}")])
    return fig, h, _ctrl('Stats', s)


@app.callback(
    Output('fault-map','figure'), Output('fault-stats','children'),
    Input('fault-ages','value'), Input('theme-store','data'),
)
def cb_faults(ages, theme):
    traces = fault_traces(ages or [])
    fig = go.Figure(data=traces)
    n_shown = sum(len(faults[faults['age_cat']==a]) for a in (ages or []))
    _geo(fig, theme=theme, height=580, title=f'Quaternary Faults — {n_shown:,} segments')
    if not traces:
        fig.add_annotation(text='Select at least one age category',
                           showarrow=False, font_size=16)
    counts = {a: f"{len(faults[faults['age_cat']==a]):,}" for a in AGE_COLORS}
    return fig, _ctrl('Counts', _stat_table(list(counts.items())))


@app.callback(
    Output('sites-map','figure'), Output('sites-bar','figure'), Output('sites-stats','children'),
    Input('sites-types','value'), Input('theme-store','data'),
)
def cb_sites(types, theme):
    d = sites[sites['type'].isin(types or [])]
    fig = go.Figure()
    for t, color in SITE_COLORS.items():
        sub = d[d['type']==t]
        if len(sub):
            fig.add_trace(go.Scattergeo(
                lat=sub['lat'], lon=sub['lon'], mode='markers',
                marker=dict(color=color, size=8, opacity=0.88,
                            line=dict(color='white', width=0.4)),
                name=t, text=sub.get('name', sub.index).astype(str),
                hoverinfo='text+name',
            ))
    _geo(fig, theme=theme, title=f'Known Geothermal Sites  (n={len(d):,})')

    vc = d['type'].value_counts().reset_index()
    vc.columns = ['type','count']
    bar = go.Figure(go.Bar(
        x=vc['count'], y=vc['type'], orientation='h',
        marker_color=[SITE_COLORS.get(t,'gray') for t in vc['type']],
        text=vc['count'], textposition='outside',
    ))
    bar.update_layout(template=_th(theme)['plotly'], height=250, showlegend=False,
                      margin=dict(l=10,r=30,t=8,b=10), xaxis_title='Count')

    s = _stat_table([('Total', f"{len(d):,}")] +
                    [(t, f"{len(d[d['type']==t]):,}") for t in (types or [])])
    return fig, bar, _ctrl('Stats', s)


@app.callback(Output('overlay-map','figure'), Input('overlay-layers','value'), Input('theme-store','data'))
def cb_overlay(layers, theme):
    layers = layers or []
    fig = go.Figure()

    if 'grav' in layers:
        fig.add_trace(go.Scattergeo(
            lat=grav_grid['lat'], lon=grav_grid['lon'], mode='markers',
            marker=dict(color=grav_grid['val'], colorscale='Blues',
                        cmin=-250, cmax=100, size=5, opacity=0.45,
                        colorbar=dict(title='Gravity mGal', x=0.85, thickness=10)),
            name='Gravity', hoverinfo='skip',
        ))
    if 'mag' in layers:
        fig.add_trace(go.Scattergeo(
            lat=mag_grid['lat'], lon=mag_grid['lon'], mode='markers',
            marker=dict(color=mag_grid['val'], colorscale='Purples',
                        cmin=-500, cmax=500, size=4, opacity=0.35,
                        colorbar=dict(title='Magnetics nT', x=1.0, thickness=10)),
            name='Magnetics', hoverinfo='skip',
        ))
    if 'hf' in layers:
        fig.add_trace(go.Scattergeo(
            lat=hf['lat'], lon=hf['lon'], mode='markers',
            marker=dict(color=hf['heat_flow'], colorscale='Reds',
                        cmin=30, cmax=200, size=4, opacity=0.7,
                        colorbar=dict(title='HF mW/m²', x=0.7, thickness=10)),
            name='Heat Flow',
            text=hf['heat_flow'].round(0).astype(str)+' mW/m²', hoverinfo='text',
        ))
    if 'bht' in layers:
        fig.add_trace(go.Scattergeo(
            lat=bht['lat'], lon=bht['lon'], mode='markers',
            marker=dict(color=bht['well_ave_hf'], colorscale='Oranges',
                        cmin=30, cmax=200, size=3, opacity=0.45),
            name='BHT', hoverinfo='skip',
        ))
    if 'faults' in layers:
        for t in fault_traces(list(AGE_COLORS.keys())):
            fig.add_trace(t)
    if 'sites' in layers:
        for t, color in SITE_COLORS.items():
            sub = sites[sites['type']==t]
            if len(sub):
                fig.add_trace(go.Scattergeo(
                    lat=sub['lat'], lon=sub['lon'], mode='markers',
                    marker=dict(color=color, size=9, opacity=0.95,
                                line=dict(color='white', width=0.5)),
                    name=t,
                ))

    _geo(fig, theme=theme, height=620, title='Layer Overlay — toggle via legend or checkboxes')
    return fig


@app.callback(Output('kde-plot','figure'), Input('tabs','active_tab'), Input('theme-store','data'))
def cb_kde(_, theme):
    configs = [
        ('gravity',   'Bouguer Gravity (mGal)', (-300, 100)),
        ('magnetics', 'Magnetic Anomaly (nT)',   (-600, 600)),
        ('heat_flow', 'Heat Flow (mW/m²)',        (10,  300)),
    ]
    fig = make_subplots(rows=1, cols=3, subplot_titles=[c[1] for c in configs])
    for ci, (feat, label, xlim) in enumerate(configs, 1):
        x = np.linspace(xlim[0], xlim[1], 300)
        for vals, color, name in [
            (rand_feat[feat].dropna(), '#4e79a7', 'Random WUS'),
            (sites_feat[feat].dropna(), '#e41a1c', 'Known Sites'),
        ]:
            kde = gaussian_kde(vals.clip(*xlim))
            fig.add_trace(go.Scatter(
                x=x, y=kde(x), mode='lines', fill='tozeroy',
                line=dict(color=color, width=2),
                fillcolor=_hex_rgba(color, 0.25),
                name=name, legendgroup=name, showlegend=(ci==1),
            ), row=1, col=ci)
        fig.update_xaxes(title_text=label, row=1, col=ci)
    fig.update_yaxes(title_text='Density', row=1, col=1)
    fig.update_layout(template=_th(theme)['plotly'], height=440,
                      margin=dict(l=40,r=10,t=50,b=40),
                      legend=dict(orientation='h', y=-0.18))
    return fig


@app.callback(Output('cov-map','figure'), Input('cov-layer','value'), Input('theme-store','data'))
def cb_coverage(layer, theme):
    grid = _cov.get(layer, next(iter(_cov.values())))
    fig = go.Figure(go.Heatmap(
        z=grid, x=_lc, y=_ac2,
        colorscale='YlOrRd', hoverongaps=False,
        colorbar=dict(title='count'),
    ))
    fig.update_layout(
        template=_th(theme)['plotly'], height=520,
        paper_bgcolor=_th(theme)['paper_bg'],
        xaxis=dict(title='Longitude', scaleanchor='y', constrain='domain'),
        yaxis=dict(title='Latitude'),
        margin=dict(l=50,r=10,t=32,b=40),
        title=f'{layer} — 0.2° grid density',
    )
    return fig


@app.callback(Output('corr-plot','figure'), Input('tabs','active_tab'), Input('theme-store','data'))
def cb_corr(_, theme):
    feats  = ['gravity','magnetics','heat_flow']
    labels = ['Gravity (mGal)', 'Magnetics (nT)', 'Heat Flow (mW/m²)']
    combined = pd.concat([rand_feat[feats].assign(src='Background'),
                          sites_feat[feats].assign(src='Known Sites')],
                         ignore_index=True)
    corr = combined[feats].corr().values

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=['Feature Correlation Matrix',
                                        'Gravity vs Heat Flow'])
    fig.add_trace(go.Heatmap(
        z=corr, x=labels, y=labels, colorscale='RdBu', zmin=-1, zmax=1,
        text=np.round(corr,3), texttemplate='%{text}',
        colorbar=dict(x=0.44, thickness=12, title='r'),
    ), row=1, col=1)

    for name, df, color in [
        ('Background',  rand_feat,  '#4e79a7'),
        ('Known Sites', sites_feat, '#e41a1c'),
    ]:
        fig.add_trace(go.Scatter(
            x=df['gravity'], y=df['heat_flow'], mode='markers',
            marker=dict(color=color, size=4 if name=='Background' else 7,
                        opacity=0.35 if name=='Background' else 0.85),
            name=name,
        ), row=1, col=2)

    fig.update_xaxes(title_text='Gravity (mGal)', row=1, col=2)
    fig.update_yaxes(title_text='Heat Flow (mW/m²)', row=1, col=2)
    fig.update_layout(template=_th(theme)['plotly'], height=500,
                      margin=dict(l=40,r=10,t=40,b=40))
    return fig


@app.callback(
    Output('feat-map','figure'),
    Output('feat-hist','figure'),
    Output('feat-stats','children'),
    Input('feat-select','value'),
    Input('feat-options','value'),
    Input('theme-store','data'),
)
def cb_feat_grid(feat_col, options, theme):
    options = options or []

    if feat_grid is None:
        fig = go.Figure()
        _geo(fig, theme=theme, height=520, title='No feature_matrix.parquet — run feature_engineering.py first')
        empty_h = go.Figure()
        empty_h.update_layout(template=_th(theme)['plotly'], height=220)
        return fig, empty_h, ''

    d = feat_grid.dropna(subset=[feat_col]).copy()
    if 'pos' in options:
        d = d[d['is_geothermal'] == 1]

    label = FEAT_LABELS.get(feat_col, feat_col)
    vmin, vmax = d[feat_col].quantile(0.02), d[feat_col].quantile(0.98)

    fig = go.Figure(go.Scattergeo(
        lat=d['lat'], lon=d['lon'], mode='markers',
        marker=dict(
            color=d[feat_col], colorscale='RdYlBu_r',
            cmin=vmin, cmax=vmax, size=4, opacity=0.75,
            colorbar=dict(title=label.split('(')[0].strip(), thickness=14),
        ),
        text=d[feat_col].round(2).astype(str),
        hoverinfo='text', name=feat_col,
    ))

    if 'sites' in options:
        for t, color in SITE_COLORS.items():
            sub = sites[sites['type'] == t]
            if len(sub):
                fig.add_trace(go.Scattergeo(
                    lat=sub['lat'], lon=sub['lon'], mode='markers',
                    marker=dict(color=color, size=7, opacity=0.9,
                                symbol='star', line=dict(color='white', width=0.4)),
                    name=t,
                ))

    title = label
    if 'pos' in options:
        title += ' — labeled cells only'
    _geo(fig, theme=theme, height=520, title=f'{title}  (n={len(d):,})')

    h = go.Figure(go.Histogram(x=d[feat_col], nbinsx=60,
                               marker_color='steelblue', opacity=0.85))
    h.add_vline(x=d[feat_col].mean(), line_dash='dash', line_color='red',
                annotation_text=f"mean {d[feat_col].mean():.1f}")
    h.update_layout(template=_th(theme)['plotly'], height=220, showlegend=False,
                    xaxis_title=label, yaxis_title='Count',
                    margin=dict(l=40,r=10,t=8,b=40))

    stats = _stat_table([
        ('n',      f"{len(d):,}"),
        ('min',    f"{d[feat_col].min():.2f}"),
        ('mean',   f"{d[feat_col].mean():.2f}"),
        ('median', f"{d[feat_col].median():.2f}"),
        ('max',    f"{d[feat_col].max():.2f}"),
        ('nulls',  f"{feat_grid[feat_col].isna().sum():,}"),
    ])
    return fig, h, _ctrl('Stats', stats)


@app.callback(
    Output('pred-map','figure'),
    Output('pred-stats','children'),
    Output('pred-table','children'),
    Input('pred-thresh','value'),
    Input('pred-filters','value'),
    Input('pred-model','value'),
    Input('theme-store','data'),
)
def cb_predictions(thresh, filters, score_col, theme):
    filters   = filters or []
    score_col = score_col or 'score'

    if scored_grid is None:
        fig = go.Figure()
        _geo(fig, theme=theme, height=600, title='No scored_grid.parquet — run train.py first')
        return fig, '', ''

    if score_col not in scored_grid.columns:
        score_col = 'score'

    d = scored_grid[scored_grid[score_col].fillna(0) >= thresh].copy()
    if 'novel' in filters:
        d = d[d['is_novel'] == 1]

    model_label = {'score': 'XGBoost', 'cnn_score': 'CNN', 'ensemble_score': 'Ensemble'}.get(score_col, score_col)

    fig = go.Figure()

    if len(d):
        cmax = scored_grid[score_col].quantile(0.99)
        hover = (d[score_col].round(3).astype(str).radd(f"{model_label} score: ")
                 + "<br>HF mean: " + d['hf_mean'].round(1).astype(str) + " mW/m²"
                 + "<br>dist_fault: " + d['dist_nearest_fault'].round(1).astype(str) + " km"
                 + "<br>novel: " + d['is_novel'].map({1:'yes', 0:'no'}))
        fig.add_trace(go.Scattergeo(
            lat=d['lat'], lon=d['lon'], mode='markers',
            marker=dict(
                color=d[score_col], colorscale='plasma',
                cmin=thresh, cmax=cmax, size=5, opacity=0.75,
                colorbar=dict(title='Score', thickness=14, x=0.93),
            ),
            text=hover, hoverinfo='text', name='Predictions',
        ))

    # Known sites overlay
    if 'sites' in filters:
        for t, color in SITE_COLORS.items():
            sub = sites[sites['type'] == t]
            if len(sub):
                fig.add_trace(go.Scattergeo(
                    lat=sub['lat'], lon=sub['lon'], mode='markers',
                    marker=dict(color=color, size=8, opacity=0.95,
                                symbol='star', line=dict(color='white', width=0.5)),
                    name=t,
                ))

    novel_label = ' (novel)' if 'novel' in filters else ''
    _geo(fig, theme=theme, height=640,
         title=f'{model_label} Predictions — score ≥ {thresh:.2f}{novel_label}  ({len(d):,} cells)')

    # Stats — rendered as inline badges for the horizontal control bar
    def _badge(label, value):
        return html.Span([
            html.Span(label, style={'opacity':'0.6', 'fontSize':'0.78rem', 'marginRight':'3px'}),
            html.Strong(value, style={'fontSize':'0.85rem', 'marginRight':'14px'}),
        ])

    stats = dbc.Card(dbc.CardBody(html.Div([
        _badge('Model',      model_label),
        _badge('Cells',      f"{len(d):,}"),
        _badge('Score mean', f"{d[score_col].mean():.3f}" if len(d) else '—'),
        _badge('Score max',  f"{d[score_col].max():.3f}"  if len(d) else '—'),
        _badge('Novel',      f"{d['is_novel'].sum():,}"   if len(d) else '—'),
    ], style={'display':'flex', 'alignItems':'center', 'flexWrap':'wrap'}),
    style={'padding':'6px 10px'}), className='mb-0')

    # Top-10 table
    top_cols = ['lon', 'lat', score_col, 'hf_mean', 'gravity_mean', 'dist_nearest_fault', 'is_novel']
    top_cols = [c for c in top_cols if c in d.columns]
    top10 = d.nlargest(10, score_col)[top_cols].round(3)
    table = html.Table([
        html.Thead(html.Tr([html.Th(c, style={'paddingRight':'12px','opacity':'0.7'})
                            for c in top10.columns])),
        html.Tbody([
            html.Tr([html.Td(str(v), style={'paddingRight':'12px'}) for v in row])
            for row in top10.itertuples(index=False)
        ]),
    ], style={'borderCollapse':'collapse'})

    return fig, stats, html.Div([
        html.Small('Top 10 by score:', className='text-muted'), table
    ])


if __name__ == '__main__':
    app.run(debug=True, port=8050)

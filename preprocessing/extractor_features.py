"""
extractor_features.py
=====================
Extracción de las características del Entregable 2 directamente desde los
archivos .mat del dataset Paderborn: ventanas de 5120 muestras (80 ms) con 25 %
de solapamiento y 300 características por ventana (temporales, envolvente,
espectro, bandas FFT logarítmicas, WPD e inter-canal). Al eliminar las columnas
constantes quedan 272.

Por defecto se procesan TODAS las condiciones de operación que haya en la
carpeta, igual que en los experimentos del proyecto: tres a 1500 rpm (N15_*) y
una a 900 rpm (N09_*). Con --condicion se procesa solo una.

Las bandas de falla (BPFO, BPFI, FTF, BSF) están calculadas para 1500 rpm y se
aplican sin cambios a las mediciones de 900 rpm. Ver la sección 7 de
docs/technical_report.md.

Al final genera el ranking de las 50 características con mayor F-score y mapas
de separabilidad.

Uso (desde la raíz del repositorio):
    python preprocessing/extractor_features.py
    python preprocessing/extractor_features.py --condicion N15_M07_F10
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import argparse
import os
import glob
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pywt
import scipy.io as sio
from scipy.signal import hilbert, welch
from scipy.stats import kurtosis, skew, f_oneway
from scipy.stats import entropy as scipy_entropy
from tqdm import tqdm

# ─── matplotlib sin display ──────────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import BoundaryNorm
import seaborn as sns

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
# Entrada: .mat en <repo>/data/raw (o PADERBORN_RAW_DIR).
# Salida:  .npy en <repo>/data/processed (o PADERBORN_DATA_DIR).
REPO         = Path(__file__).resolve().parent.parent
RUTA_DATASET = os.environ.get("PADERBORN_RAW_DIR",  str(REPO / "data" / "raw"))
RUTA_SALIDA  = os.environ.get("PADERBORN_DATA_DIR", str(REPO / "data" / "processed"))

# Parámetros de ventaneo
FS          = 64_000   # Hz de los canales HostService
WIN_SAMPLES = 5_120    # muestras por ventana (≈80 ms)
OVERLAP     = 0.25     # 25 % de solapamiento
HOP         = int(WIN_SAMPLES * (1 - OVERLAP))   # 3840 muestras

# Parámetros físicos — FAG 6203-2RSR @ 1500 rpm
FR      = 25.0
N_BALLS = 8
D_BALL  = 6.75
D_PITCH = 28.5
CONTACT = 0.0
BPFO = (N_BALLS/2)*FR*(1-(D_BALL/D_PITCH)*np.cos(CONTACT))   # ~76.4 Hz
BPFI = (N_BALLS/2)*FR*(1+(D_BALL/D_PITCH)*np.cos(CONTACT))   # ~123.6 Hz
FTF  = (FR/2)*(1-(D_BALL/D_PITCH)*np.cos(CONTACT))           # ~9.5  Hz
BSF  = (D_PITCH/(2*D_BALL))*FR*(1-((D_BALL/D_PITCH)*np.cos(CONTACT))**2)  # ~63.2 Hz
N_HARM = 4
BW     = 3.0   # Hz alrededor de cada armónico

# Rodamientos válidos de la Tabla 10 (excluye KB23/KB24/KB27)
RODAMIENTOS_VALIDOS = {
    'K001':0,'K002':0,'K003':0,'K004':0,'K005':0,'K006':0,
    'KA01':2,'KA03':2,'KA04':2,'KA05':2,'KA06':2,'KA07':2,'KA08':2,'KA09':2,'KA15':2,'KA16':2,'KA22':2,'KA30':2,
    'KI01':1,'KI03':1,'KI04':1,'KI05':1,'KI07':1,'KI08':1,'KI14':1,'KI16':1,'KI18':1,'KI21':1,
}

CANALES = ['C1', 'C2', 'Vib']
CLASE_NOMBRE = {0:'Sano', 1:'IR (pista int.)', 2:'OR (pista ext.)'}
COLORES = ['#2196F3', '#F44336', '#4CAF50']

# =============================================================================
# LECTURA DE UN ARCHIVO .mat
# =============================================================================
def leer_mat(ruta):
    """
    Devuelve dict {'phase_current_1': array, 'phase_current_2': array,
                   'vibration_1': array}
    Todos a 64 kHz (HostService). Retorna None si falla.
    """
    try:
        mat  = sio.loadmat(ruta, squeeze_me=False)
        key  = [k for k in mat if not k.startswith('_')][0]
        data = mat[key][0, 0]
        Y    = data['Y']
        señales = {}
        for i in range(Y.shape[1]):
            ch   = Y[0, i]
            name = str(ch['Name'][0]).strip() if ch['Name'].size > 0 else ''
            rst  = str(ch['Raster'][0]).strip() if ch['Raster'].size > 0 else ''
            if rst == 'HostService' and name in ('phase_current_1',
                                                  'phase_current_2',
                                                  'vibration_1'):
                señales[name] = ch['Data'].flatten().astype(np.float32)
        if len(señales) == 3:
            return señales
    except Exception:
        pass
    return None


# =============================================================================
# BLOQUE 1 — TEMPORAL (17)
# =============================================================================
def feat_tiempo(x):
    eps  = 1e-10
    N    = len(x)
    rms  = np.sqrt(np.mean(x**2)) + eps
    peak = np.max(np.abs(x)) + eps
    mabs = np.mean(np.abs(x)) + eps
    sra  = np.mean(np.sqrt(np.abs(x)))**2 + eps

    kurt_t = float(kurtosis(x, fisher=True))
    skew_t = float(skew(x))

    crest    = peak / rms
    shape    = rms  / mabs
    impulse  = peak / mabs
    clearance= peak / sra
    margin   = peak / (np.mean(np.sqrt(np.abs(x))) + eps)**2

    x_n = (x - np.mean(x)) / rms
    p25, p75 = np.percentile(x_n, [25, 75])
    iqr_norm = p75 - p25

    q    = N // 4
    e_q  = np.array([np.mean(x[i*q:(i+1)*q]**2) for i in range(4)]) + eps
    e_qn = e_q / e_q.sum()
    e_var_norm = float(np.var(e_qn))

    counts, _ = np.histogram(x_n, bins=32, density=True)
    counts += 1e-12
    amp_ent = float(scipy_entropy(counts / counts.sum()))

    thresh = 2.0
    cola   = np.sum(x_n[np.abs(x_n) > thresh]**2) + eps
    centro = np.sum(x_n[np.abs(x_n) <= thresh]**2) + eps
    tail_r = cola / centro

    return [
        crest, shape, impulse, clearance, margin,
        kurt_t, skew_t,
        iqr_norm, e_var_norm, amp_ent, tail_r,
        float(e_qn[0]), float(e_qn[1]), float(e_qn[2]), float(e_qn[3]),
        float(np.mean(np.diff(x_n)**2)),
        float(np.sum(np.diff(np.sign(x_n)) != 0)) / N,
    ]   # 17 features

NAMES_T = [
    'crest','shape','impulse','clearance','margin',
    'kurt_t','skew_t','iqr_norm','e_var_norm','amp_entropy',
    'tail_ratio','e_q0','e_q1','e_q2','e_q3',
    'diff_energy','zcr'
]
assert len(NAMES_T) == 17


# =============================================================================
# BLOQUE 2 — ENVOLVENTE (14)
# =============================================================================
def feat_envolvente(x, fs=FS):
    eps   = 1e-10
    env   = np.abs(hilbert(x))
    env_c = env - np.mean(env)

    rms_env  = np.sqrt(np.mean(env_c**2)) + eps
    kurt_env = float(kurtosis(env_c, fisher=True))
    skew_env = float(skew(env_c))
    crest_env= np.max(np.abs(env_c)) / rms_env

    N    = len(env_c)
    E_env= np.abs(np.fft.rfft(env_c)) / N
    freq = np.fft.rfftfreq(N, 1/fs)
    E2   = E_env**2
    etot = E2.sum() + eps

    def eb(fc):
        m = (freq >= fc - BW) & (freq <= fc + BW)
        return E2[m].sum() if m.any() else 0.0

    fb  = eb(BPFO)/etot
    fbi = eb(BPFI)/etot
    ff  = eb(FTF) /etot
    fs_ = eb(BSF) /etot
    f2o = eb(2*BPFO)/etot
    f2i = eb(2*BPFI)/etot
    rfi = (eb(BPFI)+eb(2*BPFI))/(eb(BPFO)+eb(2*BPFO)+eps)
    reg = np.max(E_env)/(np.mean(E_env)+eps)
    Pn  = E2/etot
    ent = float(scipy_entropy(Pn+1e-12))

    return [
        kurt_env, skew_env, crest_env,
        fb, fbi, ff, fs_,
        f2o, f2i, rfi, reg, ent,
        rms_env/(np.sqrt(np.mean(x**2))+eps),
        float(np.var(env)/(np.mean(env)**2+eps)),
    ]   # 14

NAMES_E = [
    'kurt_env','skew_env','crest_env',
    'frac_bpfo_env','frac_bpfi_env','frac_ftf_env','frac_bsf_env',
    'frac_2bpfo_env','frac_2bpfi_env',
    'ratio_fi_fo_env','reg_env','ent_env',
    'ratio_rms_env_sig','cv2_env'
]
assert len(NAMES_E) == 14


# =============================================================================
# BLOQUE 3 — ESPECTRAL AVANZADO (17)
# =============================================================================
def feat_espectro(x, fs=FS):
    eps = 1e-10
    N   = len(x)

    f_w, Pxx = welch(x, fs=fs, nperseg=N//4, noverlap=N//8)
    etot = Pxx.sum() + eps

    def ebw(lo, hi):
        return Pxx[(f_w >= lo) & (f_w < hi)].sum() / etot

    fracs = [ebw(0,100), ebw(100,500), ebw(500,2000),
             ebw(2000,8000), ebw(8000,16000), ebw(16000,32000)]

    cent = np.sum(f_w*Pxx)/(etot*(fs/2))
    disp = np.sqrt(np.sum(((f_w-cent*(fs/2))**2)*Pxx)/etot)/(fs/2)

    Pn  = Pxx/etot
    ents= float(scipy_entropy(Pn+1e-12))/np.log(len(Pn))

    Y    = np.abs(np.fft.rfft(x))/N
    fr_f = np.fft.rfftfreq(N, 1/fs)
    Y2   = Y**2
    ef   = Y2.sum()+eps

    def amp_char(fc):
        t = 0.0
        for k in range(1, N_HARM+1):
            m = (fr_f >= k*fc-BW) & (fr_f <= k*fc+BW)
            if m.any(): t += Y2[m].sum()
        return t/ef

    # Energía residual
    mask = np.zeros(len(fr_f), dtype=bool)
    for fc in [BPFO, BPFI, FTF, BSF, FR, 50, 100, 150, 200]:
        for k in range(1, N_HARM+1):
            mask |= (fr_f >= k*fc-BW) & (fr_f <= k*fc+BW)
    e_res = Y2[~mask].sum()/ef

    ptm = np.max(Y)/(np.mean(Y)+eps)

    sub = (fs//2)//8
    ks  = []
    for k in range(8):
        m = (fr_f >= k*sub) & (fr_f < (k+1)*sub)
        if m.sum() > 4:
            ks.append(float(kurtosis(Y[m], fisher=True)))
    mk = float(np.mean(ks)) if ks else 0.0

    return fracs + [cent, disp, ents,
                    amp_char(BPFO), amp_char(BPFI),
                    amp_char(FTF),  amp_char(BSF), amp_char(FR),
                    e_res, ptm, mk]   # 17

NAMES_S = [
    'frac_0_100','frac_100_500','frac_500_2k',
    'frac_2k_8k','frac_8k_16k','frac_16k_32k',
    'centroide','dispersion','ent_spec',
    'frac_bpfo_all','frac_bpfi_all','frac_ftf_all','frac_bsf_all','frac_fr_all',
    'e_residual','peak_to_mean','mean_kurt_spec'
]
# 6 bandas + centroide/dispersión/entropía + 5 frecuencias + 3 globales = 17
assert len(NAMES_S) == 17
_test = feat_espectro(np.random.randn(WIN_SAMPLES).astype(np.float32))
assert len(_test) == 17, f"feat_espectro returns {len(_test)}"


# =============================================================================
# BLOQUE 4 — FFT LOGARÍTMICA (32 bins) — extra frecuencial para CNN/MLP
# =============================================================================
def feat_fft_log(x, fs=FS, n_bins=32):
    """
    Divide el espectro en n_bins bandas con espaciado logarítmico.
    Devuelve la energía relativa en cada bin → adimensional.
    Captura la distribución broadband de manera compacta.
    """
    N    = len(x)
    Y    = np.abs(np.fft.rfft(x))/N
    fr_f = np.fft.rfftfreq(N, 1/fs)
    Y2   = Y**2
    etot = Y2.sum() + 1e-10

    f_min, f_max = 1.0, fs/2
    edges = np.logspace(np.log10(f_min), np.log10(f_max), n_bins+1)
    bins  = []
    for i in range(n_bins):
        m = (fr_f >= edges[i]) & (fr_f < edges[i+1])
        bins.append(Y2[m].sum()/etot if m.any() else 0.0)
    return bins   # 32

NAMES_F = [f'fft_log_b{i:02d}' for i in range(32)]


# =============================================================================
# BLOQUE 5 — WPD (16)
# =============================================================================
def feat_wpd(x, wavelet='db4', max_level=4):
    wp = pywt.WaveletPacket(data=x.astype(float), wavelet=wavelet,
                            mode='symmetric', maxlevel=max_level)
    nodos  = wp.get_level(max_level, 'freq')
    e      = np.array([np.sum(n.data**2) for n in nodos])
    etot   = e.sum() + 1e-10
    return list(e / etot)

NAMES_W = [f'wpd_n{i:02d}' for i in range(16)]


# =============================================================================
# BLOQUE 6 — INTER-CANAL (12)
# =============================================================================
def feat_intercanal(ventana, fs=FS):
    c1, c2, vib = [ventana[i].astype(np.float64) for i in range(3)]
    eps = 1e-10
    N   = len(c1)

    env_c1  = np.abs(hilbert(c1))
    env_c2  = np.abs(hilbert(c2))
    env_vib = np.abs(hilbert(vib))

    def corr(a, b):
        ac = a-a.mean(); bc = b-b.mean()
        d  = np.sqrt((ac**2).sum()*(bc**2).sum())
        return float((ac*bc).sum()/d) if d > 1e-12 else 0.0

    r_ev_c1_vib = corr(env_c1, env_vib)
    r_ev_c2_vib = corr(env_c2, env_vib)
    r_ev_c1_c2  = corr(env_c1, env_c2)

    Y1  = np.abs(np.fft.rfft(c1)) /N
    Yv  = np.abs(np.fft.rfft(vib))/N
    fr  = np.fft.rfftfreq(N, 1/fs)

    def eb(Ys, fc):
        m = (fr >= fc-BW) & (fr <= fc+BW)
        return np.sum(Ys[m]**2) if m.any() else 0.0

    etc1 = np.sum(Y1**2)+eps;  etv = np.sum(Yv**2)+eps
    r_bpfo= (eb(Yv,BPFO)/etv)/(eb(Y1,BPFO)/etc1+eps)
    r_bpfi= (eb(Yv,BPFI)/etv)/(eb(Y1,BPFI)/etc1+eps)
    r_bsf = (eb(Yv,BSF) /etv)/(eb(Y1,BSF) /etc1+eps)

    kc1  = abs(float(kurtosis(env_c1 -env_c1.mean(), fisher=True)))+eps
    kc2  = abs(float(kurtosis(env_c2 -env_c2.mean(), fisher=True)))+eps
    kvib = abs(float(kurtosis(env_vib-env_vib.mean(),fisher=True)))+eps
    rk1  = kvib/kc1;  rk2 = kvib/kc2

    cross = np.abs(np.conj(Y1)*Yv)
    coh   = float(np.mean(cross[:N//4]/(np.sqrt(np.sum(Y1[:N//4]**2)*np.sum(Yv[:N//4]**2))+eps)))

    mb = (fr >= BPFO-BW) & (fr <= BPFO+BW)
    if mb.any():
        ph1 = np.angle(np.fft.rfft(c1)[mb])
        ph2 = np.angle(np.fft.rfft(c2)[mb])
        phd = float(np.abs(np.mean(np.exp(1j*(ph1-ph2)))))
    else:
        phd = 0.0

    return [
        r_ev_c1_vib, r_ev_c2_vib, r_ev_c1_c2,
        r_bpfo, r_bpfi, r_bsf,
        rk1, rk2, coh, phd,
        float(np.corrcoef(c1,c2)[0,1]),
        float(np.corrcoef(c1,vib)[0,1]),
    ]   # 12

NAMES_X = [
    'r_env_c1vib','r_env_c2vib','r_env_c1c2',
    'ratio_bpfo_vc1','ratio_bpfi_vc1','ratio_bsf_vc1',
    'ratio_kurt_vc1','ratio_kurt_vc2',
    'coherencia_c1vib','phase_diff_bpfo',
    'r_lin_c1c2','r_lin_c1vib'
]
assert len(NAMES_X) == 12


# =============================================================================
# NOMBRES GLOBALES
# Por canal: 17+14+17+32+16 = 96 × 3 = 288  +  12 inter = 300
# =============================================================================
N_POR_CANAL = len(NAMES_T)+len(NAMES_E)+len(NAMES_S)+len(NAMES_F)+len(NAMES_W)
N_TOTAL     = 3*N_POR_CANAL + len(NAMES_X)

def construir_nombres():
    nms = []
    for ch in CANALES:
        for n in NAMES_T: nms.append(f'{ch}_{n}')
        for n in NAMES_E: nms.append(f'{ch}_{n}')
        for n in NAMES_S: nms.append(f'{ch}_{n}')
        for n in NAMES_F: nms.append(f'{ch}_{n}')
        for n in NAMES_W: nms.append(f'{ch}_{n}')
    nms += NAMES_X
    return nms

FEATURE_NAMES = construir_nombres()
assert len(FEATURE_NAMES) == N_TOTAL, \
    f"Nombres={len(FEATURE_NAMES)} ≠ N_TOTAL={N_TOTAL}"

print(f"  Features por canal : {N_POR_CANAL}  "
      f"(tiempo={len(NAMES_T)}, env={len(NAMES_E)}, "
      f"spec={len(NAMES_S)}, fft_log={len(NAMES_F)}, wpd={len(NAMES_W)})")
print(f"  Features inter-canal: {len(NAMES_X)}")
print(f"  TOTAL por ventana   : {N_TOTAL}")


# =============================================================================
# EXTRACCIÓN DE UNA VENTANA
# =============================================================================
def extraer_ventana(ventana):
    """ventana: (3, WIN_SAMPLES) float32  →  (N_TOTAL,) float32"""
    feats = []
    for ch in range(3):
        x = ventana[ch].astype(np.float64)
        feats.extend(feat_tiempo(x))
        feats.extend(feat_envolvente(x))
        feats.extend(feat_espectro(x))
        feats.extend(feat_fft_log(x))
        feats.extend(feat_wpd(x))
    feats.extend(feat_intercanal(ventana.astype(np.float64)))
    v = np.array(feats, dtype=np.float32)
    assert len(v) == N_TOTAL, f"Vector size mismatch: {len(v)} vs {N_TOTAL}"
    return v


# =============================================================================
# VENTANEO DE UNA SEÑAL LARGA
# =============================================================================
def ventanear(sig, win=WIN_SAMPLES, hop=HOP):
    """Genera ventanas de win muestras con paso hop hasta el fin de la señal."""
    starts = range(0, len(sig)-win+1, hop)
    return [sig[s:s+win] for s in starts]


# =============================================================================
# EXTRACCIÓN DEL DATASET COMPLETO
# =============================================================================
def extraer_dataset(ruta_dataset, ruta_salida, condicion=None):
    os.makedirs(ruta_salida, exist_ok=True)

    print("\n" + "="*65)
    print("  EXTRACTOR DESDE SEÑALES CRUDAS — Paderborn 6203")
    print("="*65)
    print(f"  Ventana : {WIN_SAMPLES} muestras  ({WIN_SAMPLES/FS*1000:.1f} ms)")
    print(f"  Overlap : {OVERLAP*100:.0f}%  →  hop = {HOP} muestras")

    # ── Recolectar archivos .mat válidos ─────────────────────────────────────
    # Estrategia: buscar TODOS los .mat de forma recursiva, luego filtrar
    # por si el código del rodamiento aparece en el nombre del archivo o
    # en algún segmento del path.
    archivos = []
    todos_mat = glob.glob(os.path.join(ruta_dataset, '**', '*.mat'), recursive=True)
    print(f"\n  Total .mat encontrados en disco: {len(todos_mat)}")
    if condicion:
        todos_mat = [r for r in todos_mat
                     if os.path.basename(r).startswith(condicion + '_')]
        print(f"  Con la condición {condicion}: {len(todos_mat)}")

    for ruta_mat in todos_mat:
        nombre_archivo = os.path.basename(ruta_mat)          # ej. N09_M07_F10_KI18_1.mat
        partes_ruta    = ruta_mat.replace('\\', '/').split('/')
        # Buscar si algún código válido aparece en el nombre del archivo o carpetas
        for cod, etiq in RODAMIENTOS_VALIDOS.items():
            # El código puede estar en el nombre del archivo (KI18) o en la carpeta (KI18/)
            if cod in nombre_archivo or any(p == cod for p in partes_ruta):
                archivos.append((ruta_mat, cod, etiq))
                break   # un archivo pertenece a un solo rodamiento

    # Deduplicar por path
    vistos   = set()
    archivos = [(r,c,e) for r,c,e in archivos if not (r in vistos or vistos.add(r))]

    if not archivos:
        print("\n⚠  No se encontraron archivos .mat válidos.")
        print("   Rutas buscadas bajo:", ruta_dataset)
        print("   Primeros 5 .mat encontrados (sin filtro):")
        for p in todos_mat[:5]:
            print("     ", p)
        print("   Asegúrate de que los archivos contienen el código del rodamiento")
        print("   (K001, KA04, KI18, etc.) en su nombre o en su carpeta padre.")
        return None, None, None, None

    print(f"\n  Archivos .mat encontrados: {len(archivos)}")
    cond_archivo = ['_'.join(os.path.basename(r).split('_')[:3])
                    for r, _, _ in archivos]
    for cond in sorted(set(cond_archivo)):
        print(f"    {cond}: {cond_archivo.count(cond)} archivos")
    for c, e in [(0,'Sano'),(1,'IR'),(2,'OR')]:
        n = sum(1 for _,_,et in archivos if et == c)
        print(f"    Clase {c} ({e:5s}): {n} archivos")

    # ── Primer paso: contar ventanas totales ─────────────────────────────────
    total_vent = 0
    for ruta, cod, etiq in archivos:
        señales = leer_mat(ruta)
        if señales is None:
            continue
        n = len(ventanear(señales['phase_current_1']))
        total_vent += n

    print(f"\n  Ventanas estimadas: {total_vent:,}")

    X_feat   = np.zeros((total_vent, N_TOTAL), dtype=np.float32)
    Y_labels = np.zeros(total_vent, dtype=np.int32)
    Y_codigos= np.empty(total_vent, dtype=object)
    Y_cond   = np.empty(total_vent, dtype=object)

    idx     = 0
    errores = 0

    for (ruta, cod, etiq), cond in tqdm(zip(archivos, cond_archivo),
                                        total=len(archivos), desc="Archivos"):
        señales = leer_mat(ruta)
        if señales is None:
            continue

        c1_wins  = ventanear(señales['phase_current_1'])
        c2_wins  = ventanear(señales['phase_current_2'])
        vib_wins = ventanear(señales['vibration_1'])
        n_win    = min(len(c1_wins), len(c2_wins), len(vib_wins))

        for i in range(n_win):
            try:
                ventana = np.stack([c1_wins[i], c2_wins[i], vib_wins[i]])
                X_feat[idx]    = extraer_ventana(ventana)
                Y_labels[idx]  = etiq
                Y_codigos[idx] = cod
                Y_cond[idx]    = cond
                idx += 1
            except Exception as e:
                errores += 1

    # Recortar al tamaño real
    X_feat    = X_feat[:idx]
    Y_labels  = Y_labels[:idx]
    Y_codigos = Y_codigos[:idx]
    Y_cond    = Y_cond[:idx]

    # Limpiar NaN/Inf
    X_feat = np.nan_to_num(X_feat, nan=0.0, posinf=0.0, neginf=0.0)

    # Eliminar columnas constantes
    var  = np.var(X_feat, axis=0)
    mask = var > 1e-15
    X_feat = X_feat[:, mask]
    nombres_limpios = [FEATURE_NAMES[i] for i in range(len(FEATURE_NAMES)) if mask[i]]
    print(f"\n  Columnas constantes eliminadas: {(~mask).sum()}")
    print(f"  Shape final: {X_feat.shape}")
    if errores:
        print(f"  ⚠ Errores en ventanas: {errores}")

    # ── Guardar ─────────────────────────────────────────────────────────────
    np.save(os.path.join(ruta_salida, 'X_feat_crudos.npy'),    X_feat)
    np.save(os.path.join(ruta_salida, 'Y_labels_crudos.npy'),  Y_labels)
    np.save(os.path.join(ruta_salida, 'Y_codigos_crudos.npy'), Y_codigos)
    np.save(os.path.join(ruta_salida, 'Y_condicion_crudos.npy'), Y_cond)
    np.save(os.path.join(ruta_salida, 'feature_names_crudos.npy'),
            np.array(nombres_limpios, dtype=object))

    print(f"\n  ✓ Guardado en: {ruta_salida}")
    print("=" * 65)

    return X_feat, Y_labels, Y_codigos, nombres_limpios


# =============================================================================
# ANÁLISIS: TOP-50 FEATURES + MAPAS
# =============================================================================
def calcular_f_oneway(X, Y):
    """F-score ANOVA por feature — mide separabilidad entre clases."""
    scores = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        grupos = [X[Y == c, j] for c in np.unique(Y)]
        if all(len(g) > 1 for g in grupos):
            try:
                F, _ = f_oneway(*grupos)
                scores[j] = float(F) if np.isfinite(F) else 0.0
            except Exception:
                scores[j] = 0.0
    return scores


def graficar_top50(X, Y, nombres, ruta_salida, Y_cod=None):
    """Genera 4 figuras: ranking, boxplots, heatmap correlación, violin."""
    print("\n  Calculando F-scores ANOVA...")
    scores = calcular_f_oneway(X, Y)
    top50  = np.argsort(scores)[::-1][:50]
    top50_names  = [nombres[i] for i in top50]
    top50_scores = scores[top50]

    # ── Figura 1: Ranking de importancia ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 16))
    y_pos   = np.arange(50)
    bars    = ax.barh(y_pos, top50_scores[::-1],
                      color=plt.cm.viridis(np.linspace(0.2, 0.9, 50)))
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top50_names[::-1], fontsize=8)
    ax.set_xlabel('F-score ANOVA (separabilidad entre clases)', fontsize=11)
    ax.set_title('Top 50 features más discriminativas\n(F-score ANOVA one-way)',
                 fontsize=13, fontweight='bold')
    ax.axvline(np.median(top50_scores), color='red', ls='--', lw=1.5,
               label=f'Mediana={np.median(top50_scores):.1f}')
    ax.legend(fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    p1 = os.path.join(ruta_salida, 'fig1_ranking_top50.png')
    fig.savefig(p1, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ fig1_ranking_top50.png")

    # ── Figura 2: Boxplots top 12 features ───────────────────────────────────
    n_box  = 12
    top12  = top50[:n_box]
    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    axes   = axes.flatten()
    for idx_ax, feat_idx in enumerate(top12):
        ax  = axes[idx_ax]
        dat = [X[Y == c, feat_idx] for c in [0, 1, 2]]
        bp  = ax.boxplot(dat, patch_artist=True, notch=True,
                         medianprops=dict(color='black', linewidth=2))
        for patch, col in zip(bp['boxes'], COLORES):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(['Sano', 'IR', 'OR'], fontsize=9)
        ax.set_title(f'{nombres[feat_idx]}\nF={scores[feat_idx]:.1f}',
                     fontsize=8, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.suptitle('Distribución por clase — Top 12 features\n(azul=Sano, rojo=IR, verde=OR)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    p2 = os.path.join(ruta_salida, 'fig2_boxplots_top12.png')
    fig.savefig(p2, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ fig2_boxplots_top12.png")

    # ── Figura 3: Heatmap de correlación entre top 25 ────────────────────────
    top25     = top50[:25]
    X_top25   = X[:, top25]
    names_25  = [nombres[i] for i in top25]
    corr_mat  = np.corrcoef(X_top25.T)

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(corr_mat, ax=ax,
                xticklabels=names_25, yticklabels=names_25,
                cmap='coolwarm', vmin=-1, vmax=1, center=0,
                linewidths=0.3, linecolor='white',
                annot=False, cbar_kws={'label': 'Correlación de Pearson'})
    ax.set_title('Mapa de correlación — Top 25 features\n'
                 '(rojo=positiva, azul=negativa)',
                 fontsize=12, fontweight='bold')
    ax.tick_params(axis='x', rotation=90, labelsize=7)
    ax.tick_params(axis='y', rotation=0,  labelsize=7)
    plt.tight_layout()
    p3 = os.path.join(ruta_salida, 'fig3_heatmap_correlacion.png')
    fig.savefig(p3, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ fig3_heatmap_correlacion.png")

    # ── Figura 4: Violin plots top 8 ─────────────────────────────────────────
    top8  = top50[:8]
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    axes  = axes.flatten()
    for idx_ax, feat_idx in enumerate(top8):
        ax = axes[idx_ax]
        dat= [X[Y == c, feat_idx] for c in [0, 1, 2]]
        vp = ax.violinplot(dat, positions=[0,1,2],
                           showmedians=True, showextrema=True)
        for i, (pc, col) in enumerate(zip(vp['bodies'], COLORES)):
            pc.set_facecolor(col)
            pc.set_alpha(0.7)
        vp['cmedians'].set_color('black')
        vp['cmedians'].set_linewidth(2)
        ax.set_xticks([0,1,2])
        ax.set_xticklabels(['Sano','IR','OR'], fontsize=9)
        ax.set_title(f'{nombres[feat_idx]}\nF={scores[feat_idx]:.1f}',
                     fontsize=8, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.suptitle('Distribución por clase — Top 8 features (violin)\n'
                 '(azul=Sano, rojo=IR, verde=OR)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    p4 = os.path.join(ruta_salida, 'fig4_violin_top8.png')
    fig.savefig(p4, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ fig4_violin_top8.png")

    # ── Figura 5: Mapa de medias normalizadas por clase (heatmap 3×50) ───────
    X_top50_n = (X[:, top50] - X[:, top50].mean(0)) / (X[:, top50].std(0)+1e-10)
    medias    = np.array([X_top50_n[Y == c].mean(0) for c in [0,1,2]])

    fig, ax = plt.subplots(figsize=(22, 4))
    im = ax.imshow(medias, aspect='auto', cmap='RdBu_r', vmin=-2, vmax=2)
    ax.set_yticks([0,1,2])
    ax.set_yticklabels(['Sano','IR','OR'], fontsize=11)
    ax.set_xticks(np.arange(50))
    ax.set_xticklabels(top50_names, rotation=90, fontsize=6.5)
    ax.set_title('Media normalizada por clase — Top 50 features\n'
                 '(rojo = clase alta, azul = clase baja)',
                 fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, label='σ sobre la media global')
    plt.tight_layout()
    p5 = os.path.join(ruta_salida, 'fig5_mapa_medias_por_clase.png')
    fig.savefig(p5, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ fig5_mapa_medias_por_clase.png")

    # ── Figura 6: Mapa por rodamiento — mediana de la feature más discriminativa ──
    top1_idx = top50[0]
    fig, ax  = plt.subplots(figsize=(14, 5))
    rods_ord = list(RODAMIENTOS_VALIDOS.keys())
    vals_rod = []
    for rod in rods_ord:
        if Y_cod is not None:
            mask_r = np.array([str(c) == rod for c in Y_cod])
            vals = X[mask_r, top1_idx] if mask_r.any() else np.array([0.0])
        else:
            # fallback: agrupar solo por clase (menos preciso)
            vals = X[Y == RODAMIENTOS_VALIDOS[rod], top1_idx]
        vals_rod.append(float(np.median(vals)) if len(vals) > 0 else 0.0)

    colores_bar = [COLORES[RODAMIENTOS_VALIDOS[r]] for r in rods_ord]
    ax.bar(rods_ord, vals_rod, color=colores_bar, edgecolor='black', linewidth=0.7)
    ax.set_title(f'Mediana de "{nombres[top1_idx]}" por rodamiento\n'
                 '(azul=Sano, rojo=IR, verde=OR)',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('Rodamiento')
    ax.set_ylabel(nombres[top1_idx])
    ax.tick_params(axis='x', rotation=45)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    p6 = os.path.join(ruta_salida, 'fig6_feature_por_rodamiento.png')
    fig.savefig(p6, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ fig6_feature_por_rodamiento.png")

    return top50_names, top50_scores


# =============================================================================
# MAIN
# =============================================================================
if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Extracción de características (Entregable 2)')
    ap.add_argument('--condicion', default=None,
                    help='procesar solo una condición, p. ej. N15_M07_F10 '
                         '(por defecto, todas)')
    args = ap.parse_args()

    X, Y, Y_cod, nombres = extraer_dataset(RUTA_DATASET, RUTA_SALIDA, args.condicion)

    if X is not None and len(X) > 0:
        print("\nGenerando figuras...")
        top_names, top_scores = graficar_top50(X, Y, nombres, RUTA_SALIDA, Y_cod=Y_cod)

        print("\n  Top 10 features:")
        for i, (n, s) in enumerate(zip(top_names[:10], top_scores[:10])):
            print(f"    {i+1:2d}. {n:<40s}  F={s:.1f}")

        print(f"\n  Dataset listo: {X.shape[0]:,} ventanas × {X.shape[1]} features")
        print(f"  Figuras guardadas en: {RUTA_SALIDA}")
    else:
        print("\n⚠  Extracción vacía — revisa RUTA_DATASET.")

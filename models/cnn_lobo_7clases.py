"""
Entregable 2, experimento E1: CNN con 7 clases (subtipo de daño), Top-50 F-score.

Se publica con la asignación de subtipos que se usó en el experimento. Varias
etiquetas no coinciden con la documentación del dataset (por ejemplo, KA04 es
daño real y KA03/KI03 son de grabador eléctrico, no EDM). Ver el apéndice A de
docs/technical_report.md. El mapeo corregido está en cnn_lobo_v12.py.
"""
import os
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import f_classif
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURACION — 7 CLASES
# =============================================================================
# Clases del problema (subtipo de daño = clase independiente):
#   0 : Sano
#   1 : IR — EDM        (KI03, KI08)
#   2 : IR — Fatiga     (KI01, KI14, KI16, KI18, KI21)
#   3 : IR — Taladro    (KI04, KI07)
#   4 : OR — EDM        (KA03, KA09)
#   5 : OR — Fatiga     (KA01, KA06, KA15, KA16, KA22, KA30)
#   6 : OR — Taladro    (KA04, KA07, KA08)
#
# EXCLUIDOS: KI05 (IR-Grabador) y KA05 (OR-Grabador)
#   → sin clase asignada, se filtran del dataset
#
# LOBO: 9 folds — 1 rodamiento test por fold, uno de cada subtipo principal
#   Fold 1 : K001  → Sano
#   Fold 2 : K003  → Sano
#   Fold 3 : K004  → Sano
#   Fold 4 : KI03  → IR-EDM    (KI08 queda en train)
#   Fold 5 : KI14  → IR-Fatiga (KI01,KI16,KI18,KI21 en train)
#   Fold 6 : KI04  → IR-Taladro(KI07 en train)
#   Fold 7 : KA03  → OR-EDM    (KA09 en train)
#   Fold 8 : KA15  → OR-Fatiga (KA01,KA06,KA16,KA22,KA30 en train)
#   Fold 9 : KA04  → OR-Taladro(KA07, KA08 en train)

# ── Rodamientos LOBO (rotan como test, 1 por fold) ────────────────────────────
SANO_LOBO = ['K001', 'K003', 'K004']
IR_LOBO   = ['KI03', 'KI14', 'KI04']   # EDM | Fatiga | Taladro
OR_LOBO   = ['KA03', 'KA15', 'KA04']   # EDM | Fatiga | Taladro

# ── Rodamientos FIJO (siempre en train) ───────────────────────────────────────
SANO_FIJO = ['K002', 'K005', 'K006']
IR_FIJO   = ['KI01', 'KI07', 'KI08', 'KI16', 'KI18', 'KI21']
OR_FIJO   = ['KA01', 'KA06', 'KA07', 'KA08', 'KA09', 'KA16', 'KA22', 'KA30']

# ── Etiqueta de clase por rodamiento (7 clases) ───────────────────────────────
ETIQUETA_ROD = {
    # Sano → 0
    'K001':0,'K002':0,'K003':0,'K004':0,'K005':0,'K006':0,
    # IR-EDM → 1
    'KI03':1,'KI08':1,
    # IR-Fatiga → 2
    'KI01':2,'KI14':2,'KI16':2,'KI18':2,'KI21':2,
    # IR-Taladro → 3
    'KI04':3,'KI07':3,
    # OR-EDM → 4
    'KA03':4,'KA09':4,
    # OR-Fatiga → 5
    'KA01':5,'KA06':5,'KA15':5,'KA16':5,'KA22':5,'KA30':5,
    # OR-Taladro → 6
    'KA04':6,'KA07':6,'KA08':6,
    # KI05, KA05 (Grabador) → excluidos, NO aparecen aquí
}

N_CLASES = 7

NOMBRES_CLASE = {
    0: 'Sano',
    1: 'IR-EDM',
    2: 'IR-Fatiga',
    3: 'IR-Taladro',
    4: 'OR-EDM',
    5: 'OR-Fatiga',
    6: 'OR-Taladro',
}

SUBTIPO_ROD = {
    'K001':'Sano','K002':'Sano','K003':'Sano',
    'K004':'Sano','K005':'Sano','K006':'Sano',
    'KI01':'Fatiga','KI03':'EDM','KI04':'Taladro',
    'KI07':'Taladro','KI08':'EDM',
    'KI14':'Fatiga','KI16':'Fatiga','KI18':'Fatiga','KI21':'Fatiga',
    'KA01':'Fatiga','KA03':'EDM','KA04':'Taladro',
    'KA06':'Fatiga','KA07':'Taladro','KA08':'Taladro',
    'KA09':'EDM','KA15':'Fatiga','KA16':'Fatiga',
    'KA22':'Fatiga','KA30':'Fatiga',
}

# Colores por clase para gráficas (degradados dentro de IR y OR)
COLOR_CLASE = {
    0: '#42A5F5',  # Sano — azul
    1: '#B71C1C',  # IR-EDM — rojo oscuro
    2: '#EF5350',  # IR-Fatiga — rojo medio
    3: '#FF8A80',  # IR-Taladro — rojo claro/salmón
    4: '#1B5E20',  # OR-EDM — verde oscuro
    5: '#66BB6A',  # OR-Fatiga — verde medio
    6: '#B9F6CA',  # OR-Taladro — verde claro
}

# Por defecto se leen de <repo>/data/processed. Para usar otra carpeta,
# definir la variable de entorno PADERBORN_DATA_DIR.
DATA_DIR   = Path(os.environ.get(
    "PADERBORN_DATA_DIR",
    Path(__file__).resolve().parent.parent / "data" / "processed"))
RUTA_X     = DATA_DIR / "X_feat_crudos.npy"
RUTA_COD   = DATA_DIR / "Y_codigos_crudos.npy"
RUTA_NAMES = DATA_DIR / "feature_names_crudos.npy"

TOP_K      = 50
EPOCAS     = 50
BATCH_SIZE = 256
LR         = 0.001

EXPERIMENTO = "CNN Top-50 | LOBO 9-fold | 7 clases (subtipo de daño)"


# =============================================================================
# MODELO — 7 clases de salida
# =============================================================================
class CNN1D_Top50(nn.Module):
    def __init__(self, n_features=50, num_classes=7, dropout=0.4):
        super().__init__()
        self.conv1 = nn.Conv1d(1,  64, kernel_size=7, padding=3)
        self.bn1   = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn2   = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(2)

        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm1d(256)
        self.gap   = nn.AdaptiveAvgPool1d(1)

        self.fc1   = nn.Linear(256, 128)
        self.drop1 = nn.Dropout(dropout)
        self.fc2   = nn.Linear(128, 64)
        self.drop2 = nn.Dropout(dropout * 0.6)
        self.fc3   = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x))); x = self.pool1(x)
        x = F.relu(self.bn2(self.conv2(x))); x = self.pool2(x)
        x = F.relu(self.bn3(self.conv3(x))); x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.drop1(F.relu(self.fc1(x)))
        x = self.drop2(F.relu(self.fc2(x)))
        return self.fc3(x)


# =============================================================================
# UTILIDADES
# =============================================================================
def limpiar_global(X, names):
    X    = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mask = np.var(X, axis=0) > 1e-15
    return X[:, mask], [n for n, m in zip(names, mask) if m]


def calcular_fpr_por_clase(y_true, y_pred, n_clases=N_CLASES):
    """False Positive Rate por clase (one-vs-rest)."""
    fprs = []
    for c in range(n_clases):
        yt = (np.array(y_true) == c).astype(int)
        yp = (np.array(y_pred) == c).astype(int)
        fp = np.sum((yp == 1) & (yt == 0))
        tn = np.sum((yp == 0) & (yt == 0))
        fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
    return fprs


def construir_folds(sano_lobo, ir_lobo, or_lobo,
                    sano_fijo, ir_fijo, or_fijo,
                    rods_presentes):
    """
    9 folds LOBO — 1 rodamiento test por fold.
    Train = todos los demás rodamientos del pool (excluidos Grabador).
    """
    sl  = [r for r in sano_lobo if r in rods_presentes]
    il  = [r for r in ir_lobo   if r in rods_presentes]
    ol  = [r for r in or_lobo   if r in rods_presentes]
    sf  = [r for r in sano_fijo if r in rods_presentes]
    if_ = [r for r in ir_fijo   if r in rods_presentes]
    of  = [r for r in or_fijo   if r in rods_presentes]

    todos = sl + sf + il + if_ + ol + of

    print(f"\n  {'─'*65}")
    print(f"  POOL: {len(todos)} rodamientos  |  9 folds LOBO")
    print(f"  (KI05/KA05 Grabador excluidos — sin clase asignada)")
    print(f"  {'─'*65}")
    print(f"  Sano  LOBO: {sl}   FIJO: {sf}")
    print(f"  IR    LOBO: {il}  subtipo: {[SUBTIPO_ROD.get(r) for r in il]}")
    print(f"  IR    FIJO: {if_}")
    print(f"  OR    LOBO: {ol}  subtipo: {[SUBTIPO_ROD.get(r) for r in ol]}")
    print(f"  OR    FIJO: {of}")
    print(f"  Train/fold: {len(todos)-1} rodamientos")
    print(f"  {'─'*65}")

    folds = []
    for fold_id, rod_test in enumerate(sl + il + ol, start=1):
        train_rods = [r for r in todos if r != rod_test]
        clase_id   = ETIQUETA_ROD[rod_test]
        folds.append({
            'fold_id':  fold_id,
            'test':     rod_test,
            'train':    train_rods,
            'subtipo':  SUBTIPO_ROD.get(rod_test, '?'),
            'clase_id': clase_id,
            'clase_nom':NOMBRES_CLASE[clase_id],
        })
        print(f"  Fold {fold_id:02d}: test={rod_test}  "
              f"({NOMBRES_CLASE[clase_id]})  | train={len(train_rods)} rods")
    print()
    return folds


# =============================================================================
# TABLA DE RESULTADOS — 7 clases
# =============================================================================
def graficar_tabla_resultados(metricas_globales, nombre_exp, n_folds,
                               guardar='tabla_resultados_7c.png'):
    nombres_cls = [NOMBRES_CLASE[i] for i in range(N_CLASES)]

    BG_HEADER = '#1a3a5c'
    BG_EXP    = '#1e2d40'
    FG_HEADER = '#00d4ff'
    FG_WHITE  = '#ffffff'
    FG_LIGHT  = '#cce8ff'
    ALTS      = ['#1e2d40', '#243448']

    cols       = ['Experimento','Clase','Precisión','Sensibilidad','F1-Score','T.Error','FPR']
    col_widths = [0.17, 0.13, 0.12, 0.13, 0.12, 0.11, 0.11]

    row_h  = 0.48
    n_rows = 1 + N_CLASES
    fig_h  = row_h * n_rows + 0.8
    fig, ax = plt.subplots(figsize=(14, fig_h))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    fig.patch.set_facecolor('#0d1b2a')

    x_starts   = np.cumsum([0] + col_widths[:-1])
    row_height = 1.0 / (n_rows + 0.4)

    def draw_cell(x, y, w, h, text, bg, fg, fs=9, bold=False):
        rect = mpatches.FancyBboxPatch(
            (x+0.003, y-h+0.008), w-0.006, h-0.012,
            boxstyle="round,pad=0.004", linewidth=0, facecolor=bg, zorder=1)
        ax.add_patch(rect)
        ax.text(x+w/2, y-h/2, text, ha='center', va='center',
                fontsize=fs, color=fg,
                fontweight='bold' if bold else 'normal', zorder=2)

    # Encabezado
    y_hdr = 1.0
    for j, (col, w) in enumerate(zip(cols, col_widths)):
        draw_cell(x_starts[j], y_hdr, w, row_height, col,
                  BG_HEADER, FG_HEADER, fs=9.5, bold=True)

    # Columna Experimento — ocupa toda la altura de datos
    draw_cell(x_starts[0], y_hdr - row_height, col_widths[0],
              row_height * N_CLASES,
              f"{nombre_exp}\n({n_folds} evals LOBO)",
              BG_EXP, FG_LIGHT, fs=8)

    prec = metricas_globales['precision_por_clase']
    rec  = metricas_globales['recall_por_clase']
    f1c  = metricas_globales['f1_por_clase']
    fpr  = metricas_globales['fpr_por_clase']

    for ci, cls_name in enumerate(nombres_cls):
        y_row = y_hdr - (ci + 1) * row_height
        bg    = ALTS[ci % 2]

        draw_cell(x_starts[1], y_row, col_widths[1], row_height,
                  cls_name, bg, FG_WHITE, fs=8.5)
        draw_cell(x_starts[2], y_row, col_widths[2], row_height,
                  f"{prec[ci]:.3f}", bg, FG_WHITE)
        draw_cell(x_starts[3], y_row, col_widths[3], row_height,
                  f"{rec[ci]:.3f}", bg, FG_WHITE)
        draw_cell(x_starts[4], y_row, col_widths[4], row_height,
                  f"{f1c[ci]:.3f}", bg, FG_WHITE)
        draw_cell(x_starts[5], y_row, col_widths[5], row_height,
                  f"{1-rec[ci]:.3f}", bg, FG_WHITE)
        draw_cell(x_starts[6], y_row, col_widths[6], row_height,
                  f"{fpr[ci]:.3f}", bg, FG_WHITE)

    acc_g  = metricas_globales['acc_global']
    f1_mac = metricas_globales['f1_macro']
    ax.text(0.5, 0.01,
            f"Accuracy global: {acc_g:.3f}   |   Macro-F1: {f1_mac:.3f}",
            ha='center', va='bottom', fontsize=10,
            color='#00d4ff', fontweight='bold',
            transform=ax.transAxes)

    plt.tight_layout(pad=0.1)
    plt.savefig(guardar, dpi=180, bbox_inches='tight', facecolor='#0d1b2a')
    plt.show()
    print(f"  Tabla guardada: {guardar}")


# =============================================================================
# BUCLE LOBO PRINCIPAL
# =============================================================================
def ejecutar_lobo():
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_pin = torch.cuda.is_available()
    print(f"\nDispositivo: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ── Cargar ────────────────────────────────────────────────────────────────
    print("\nCargando datos...")
    X_raw  = np.load(RUTA_X).astype(np.float32)
    Y_cod  = np.load(RUTA_COD, allow_pickle=True)
    names  = list(np.load(RUTA_NAMES, allow_pickle=True))
    print(f"  Shape original: {X_raw.shape}")

    # ── Filtrar: excluir Grabador (KI05, KA05) y reasignar etiquetas 7-clase ──
    print("\nFiltrando rodamientos y asignando 7 clases...")
    mask_valid = np.array([cod in ETIQUETA_ROD for cod in Y_cod])
    X_all      = X_raw[mask_valid]
    Y_cod      = Y_cod[mask_valid]
    Y_cls      = np.array([ETIQUETA_ROD[cod] for cod in Y_cod], dtype=np.int64)

    print(f"  Shape filtrado : {X_all.shape}  (excluidos KI05/KA05)")
    print(f"\n  Distribución de las 7 clases:")
    for c in range(N_CLASES):
        n = (Y_cls == c).sum()
        print(f"    Clase {c} ({NOMBRES_CLASE[c]:<12}): {n:>6,} ventanas")

    # ── Limpieza de features ──────────────────────────────────────────────────
    X_all, names_clean = limpiar_global(X_all, names)
    n_feat = X_all.shape[1]
    print(f"\n  Features tras limpieza: {n_feat}  |  TOP-K: {TOP_K}")

    # ── Construir folds ───────────────────────────────────────────────────────
    rods_presentes = set(np.unique(Y_cod))
    folds  = construir_folds(SANO_LOBO, IR_LOBO, OR_LOBO,
                             SANO_FIJO, IR_FIJO, OR_FIJO,
                             rods_presentes)
    n_folds = len(folds)
    if n_folds == 0:
        print("ERROR: sin folds. Verifica los rodamientos.")
        return

    print(f"Config: {EPOCAS} épocas | batch={BATCH_SIZE} | lr={LR} | top-k={TOP_K}\n")

    # ── Estructuras de resultados ─────────────────────────────────────────────
    resultados_train   = []
    resultados_test    = []
    f1_por_fold        = []
    todas_preds        = []
    todas_etiquetas    = []
    historial_loss     = []
    votos_features     = np.zeros(n_feat, dtype=int)
    etiquetas_por_eval = []   # nombre del rodamiento evaluado
    clase_por_eval     = []   # clase (0-6) del rodamiento evaluado
    prec_por_fold      = []
    rec_por_fold       = []
    fpr_por_fold       = []

    labels_7 = list(range(N_CLASES))

    # ── Loop LOBO ─────────────────────────────────────────────────────────────
    for fold_info in tqdm(folds, desc="LOBO"):
        fold_id    = fold_info['fold_id']
        rod_test   = fold_info['test']
        train_rods = fold_info['train']
        subtipo    = fold_info['subtipo']
        clase_nom  = fold_info['clase_nom']

        mask_train = np.isin(Y_cod, train_rods)
        X_tr_raw   = X_all[mask_train]
        Y_tr_np    = Y_cls[mask_train]

        if len(X_tr_raw) == 0:
            tqdm.write(f"  [Fold {fold_id}] Sin muestras de train — skipped")
            continue

        tqdm.write(f"\n  [Fold {fold_id:02d}] Test: {rod_test} ({clase_nom} — {subtipo})"
                   f"  |  Train: {len(X_tr_raw):,} ventanas")

        # ── Selección Top-K sobre train ───────────────────────────────────────
        f_scores = np.nan_to_num(f_classif(X_tr_raw, Y_tr_np)[0])
        top_idx  = np.argsort(f_scores)[::-1][:TOP_K]
        X_tr_k   = X_tr_raw[:, top_idx]
        votos_features[top_idx] += 1

        # ── Escalado ──────────────────────────────────────────────────────────
        scaler   = RobustScaler()
        X_tr_sc  = scaler.fit_transform(X_tr_k).astype(np.float32)

        # ── Tensores train ────────────────────────────────────────────────────
        X_tr_t = torch.tensor(X_tr_sc[:, np.newaxis, :])
        Y_tr_t = torch.tensor(Y_tr_np, dtype=torch.long)

        # ── Class weights (7 clases) ──────────────────────────────────────────
        clases_en_train = np.unique(Y_tr_np)
        pesos_np        = compute_class_weight('balanced',
                                               classes=clases_en_train,
                                               y=Y_tr_np)
        pesos_full      = np.ones(N_CLASES, dtype=np.float32)
        for c, p in zip(clases_en_train, pesos_np):
            pesos_full[c] = p
        pesos_t = torch.tensor(pesos_full).to(device)

        train_ld = DataLoader(TensorDataset(X_tr_t, Y_tr_t),
                              batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
                              pin_memory=use_pin, num_workers=0)

        # ── Modelo, criterio, optimizador ─────────────────────────────────────
        modelo      = CNN1D_Top50(n_features=TOP_K, num_classes=N_CLASES).to(device)
        criterio    = nn.CrossEntropyLoss(weight=pesos_t)
        optimizador = optim.AdamW(modelo.parameters(), lr=LR, weight_decay=1e-4)
        scheduler   = optim.lr_scheduler.CosineAnnealingLR(
                          optimizador, T_max=EPOCAS, eta_min=1e-5)

        # ── Entrenamiento ─────────────────────────────────────────────────────
        modelo.train()
        loss_fold = []
        for epoca in tqdm(range(EPOCAS), desc=f"    Fold {fold_id}", leave=False):
            loss_ep = 0.0
            for bx, by in train_ld:
                bx, by = bx.to(device), by.to(device)
                optimizador.zero_grad()
                loss = criterio(modelo(bx), by)
                loss.backward()
                nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
                optimizador.step()
                loss_ep += loss.item()
            loss_fold.append(loss_ep / len(train_ld))
            scheduler.step()
        historial_loss.append(loss_fold)

        # ── Accuracy en train ─────────────────────────────────────────────────
        modelo.eval()
        cor_tr = tot_tr = 0
        with torch.no_grad():
            for bx, by in train_ld:
                p = torch.argmax(modelo(bx.to(device)), dim=1)
                cor_tr += (p == by.to(device)).sum().item()
                tot_tr += by.size(0)
        acc_train = 100 * cor_tr / tot_tr
        resultados_train.append(acc_train)

        # ── Evaluación LOBO — rodamiento oculto ───────────────────────────────
        mask_rod  = (Y_cod == rod_test)
        X_rod_raw = X_all[mask_rod]
        Y_rod_np  = Y_cls[mask_rod]

        if len(X_rod_raw) == 0:
            tqdm.write(f"    [{rod_test}] sin muestras — skipped")
        else:
            X_rod_k  = X_rod_raw[:, top_idx]
            X_rod_sc = scaler.transform(X_rod_k).astype(np.float32)
            X_rod_t  = torch.tensor(X_rod_sc[:, np.newaxis, :])
            Y_rod_t  = torch.tensor(Y_rod_np, dtype=torch.long)

            rod_ld = DataLoader(TensorDataset(X_rod_t, Y_rod_t),
                                batch_size=BATCH_SIZE, shuffle=False,
                                pin_memory=use_pin, num_workers=0)

            preds_rod = []
            modelo.eval()
            with torch.no_grad():
                for bx, by in rod_ld:
                    p = torch.argmax(modelo(bx.to(device)), dim=1).cpu().numpy()
                    preds_rod.extend(p)
                    todas_preds.extend(p)
                    todas_etiquetas.extend(by.numpy())

            acc_rod = 100 * np.mean(np.array(preds_rod) == Y_rod_np)
            f1_rod  = f1_score(Y_rod_np, preds_rod, average='macro',
                               labels=labels_7, zero_division=0)
            prec_f  = precision_score(Y_rod_np, preds_rod, average=None,
                                      labels=labels_7, zero_division=0)
            rec_f   = recall_score(Y_rod_np, preds_rod, average=None,
                                   labels=labels_7, zero_division=0)
            fpr_f   = calcular_fpr_por_clase(Y_rod_np, preds_rod)

            resultados_test.append(acc_rod)
            f1_por_fold.append(f1_rod)
            prec_por_fold.append(prec_f)
            rec_por_fold.append(rec_f)
            fpr_por_fold.append(fpr_f)
            etiquetas_por_eval.append(rod_test)
            clase_por_eval.append(ETIQUETA_ROD[rod_test])

            tqdm.write(f"    [{rod_test}] Acc {acc_rod:5.1f}% | F1 {f1_rod:.3f}")

        tqdm.write(f"  [Fold {fold_id:02d}] Train {acc_train:5.1f}%")
        del modelo, X_tr_t, Y_tr_t, train_ld
        torch.cuda.empty_cache()

    # ── Resumen global ────────────────────────────────────────────────────────
    n_completados  = len(resultados_test)
    n_entrenamientos = len(resultados_train)

    acc_global  = np.mean(np.array(todas_preds) == np.array(todas_etiquetas))
    f1_global   = f1_score(todas_etiquetas, todas_preds, average='macro',
                            labels=labels_7, zero_division=0)
    prec_global = precision_score(todas_etiquetas, todas_preds, average=None,
                                  labels=labels_7, zero_division=0)
    rec_global  = recall_score(todas_etiquetas, todas_preds, average=None,
                               labels=labels_7, zero_division=0)
    f1_por_cls  = f1_score(todas_etiquetas, todas_preds, average=None,
                           labels=labels_7, zero_division=0)
    fpr_global  = calcular_fpr_por_clase(todas_etiquetas, todas_preds)

    nombres_target = [NOMBRES_CLASE[i] for i in range(N_CLASES)]

    print(f"\n{'='*70}")
    print(f"  CNN 7-clases — {n_entrenamientos} entrenamientos | {n_completados} evaluaciones")
    print(f"  Rodamientos evaluados: {etiquetas_por_eval}")
    print(f"  Acc. Train media : {np.mean(resultados_train):.2f}% ± {np.std(resultados_train):.2f}%")
    print(f"  Acc. LOBO  media : {np.mean(resultados_test):.2f}% ± {np.std(resultados_test):.2f}%")
    print(f"  Macro-F1  media  : {np.mean(f1_por_fold):.4f} ± {np.std(f1_por_fold):.4f}")
    print(f"  Macro-F1  global : {f1_global:.4f}")
    print(f"{'='*70}\n")
    print(classification_report(todas_etiquetas, todas_preds,
                                 target_names=nombres_target, digits=4))

    metricas_globales = {
        'acc_global':          acc_global,
        'precision_por_clase': prec_global,
        'recall_por_clase':    rec_global,
        'f1_por_clase':        f1_por_cls,
        'fpr_por_clase':       fpr_global,
        'f1_macro':            f1_global,
    }

    # ── FIGURA 1: Tabla de resultados ─────────────────────────────────────────
    graficar_tabla_resultados(metricas_globales, EXPERIMENTO,
                              n_completados, 'tabla_resultados_7c.png')

    # ── FIGURA 2: Matriz de confusión 7×7 ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 8))
    cm = confusion_matrix(todas_etiquetas, todas_preds, labels=labels_7)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=nombres_target, yticklabels=nombres_target,
                linewidths=0.5, linecolor='#e0e0e0')
    ax.set_title(f'Matriz de confusión LOBO — 7 clases ({n_completados} folds)',
                 fontweight='bold', fontsize=13)
    ax.set_ylabel('Etiqueta real', fontsize=11)
    ax.set_xlabel('Predicción del modelo', fontsize=11)
    ax.tick_params(axis='x', rotation=35)
    ax.tick_params(axis='y', rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_7clases.png', dpi=150)
    plt.show()

    # ── FIGURA 3: Convergencia ────────────────────────────────────────────────
    if historial_loss:
        lp = np.mean(historial_loss, axis=0)
        ls = np.std(historial_loss,  axis=0)
        ep = range(1, EPOCAS + 1)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(ep, lp, '#2196F3', lw=2, label='Loss promedio')
        ax.fill_between(ep, lp-ls, lp+ls, alpha=0.2, color='#2196F3',
                        label=f'Desv. std ({n_entrenamientos} folds)')
        ax.set_title(f'Convergencia — CNN 7-clases ({n_entrenamientos} folds)',
                     fontweight='bold')
        ax.set_xlabel('Época'); ax.set_ylabel('Cross-Entropy Loss')
        ax.legend(); ax.grid(ls='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig('convergencia_7c.png', dpi=150)
        plt.show()

    # ── FIGURA 4: Accuracy por rodamiento (colores por clase-subtipo) ─────────
    colores_bar = [COLOR_CLASE[c] for c in clase_por_eval]
    labels_x    = [f"{r}\n{SUBTIPO_ROD.get(r,'')}" for r in etiquetas_por_eval]

    fig, ax = plt.subplots(figsize=(max(12, n_completados * 1.6), 6))
    bars = ax.bar(labels_x, resultados_test, color=colores_bar,
                  edgecolor='white', linewidth=0.8)
    ax.axhline(np.mean(resultados_test), color='black', ls='-', lw=1.8,
               label=f'Media LOBO {np.mean(resultados_test):.1f}%')
    ax.axhline(100/N_CLASES, color='#B71C1C', ls=':', lw=1.5,
               label=f'Azar (1/{N_CLASES} = {100/N_CLASES:.1f}%)')
    ax.set_ylim(0, 115)
    ax.set_ylabel('Accuracy LOBO (%)', fontsize=11)
    ax.set_xlabel('Rodamiento evaluado', fontsize=11)
    ax.set_title(f'CNN 7-clases — Accuracy por rodamiento ({n_completados} evaluaciones LOBO)',
                 fontweight='bold', fontsize=12)

    # Leyenda de colores por clase
    parches = [mpatches.Patch(color=COLOR_CLASE[c], label=NOMBRES_CLASE[c])
               for c in range(N_CLASES)]
    ax.legend(handles=parches, fontsize=8, loc='upper left',
              ncol=2, title='Clase evaluada', title_fontsize=8)

    ax.tick_params(axis='x', rotation=0)
    for i, v in enumerate(resultados_test):
        ax.text(i, v + 1.5, f'{v:.1f}%', ha='center', fontsize=9, fontweight='bold')
    plt.tight_layout()
    plt.savefig('lobo_7clases.png', dpi=150)
    plt.show()

    # ── FIGURA 5: F1 por rodamiento ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(max(12, n_completados * 1.6), 5))
    ax.bar(labels_x, f1_por_fold, color=colores_bar,
           edgecolor='white', linewidth=0.8)
    ax.axhline(np.mean(f1_por_fold), color='black', ls='-', lw=1.8,
               label=f'Media F1 {np.mean(f1_por_fold):.3f}')
    ax.axhline(1/N_CLASES, color='#B71C1C', ls=':', lw=1.5,
               label=f'Azar (1/{N_CLASES} = {1/N_CLASES:.3f})')
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Macro-F1', fontsize=11)
    ax.set_xlabel('Rodamiento evaluado', fontsize=11)
    ax.set_title(f'CNN 7-clases — Macro-F1 por rodamiento ({n_completados} evaluaciones)',
                 fontweight='bold', fontsize=12)
    ax.legend(handles=parches, fontsize=8, loc='upper left',
              ncol=2, title='Clase evaluada', title_fontsize=8)
    for i, v in enumerate(f1_por_fold):
        ax.text(i, v + 0.015, f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')
    plt.tight_layout()
    plt.savefig('f1_7clases.png', dpi=150)
    plt.show()

    # ── FIGURA 6: Estabilidad de features ─────────────────────────────────────
    top_vot = np.argsort(votos_features)[::-1][:25]
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.barh(range(25), votos_features[top_vot][::-1],
            color='#5C6BC0', edgecolor='white')
    ax.set_yticks(range(25))
    ax.set_yticklabels([names_clean[i] for i in top_vot[::-1]], fontsize=8)
    ax.set_xlabel(f'Folds donde aparece en Top-{TOP_K} (max {n_folds})')
    ax.set_title(f'Estabilidad de features — Top-{TOP_K} a lo largo de {n_folds} folds',
                 fontweight='bold')
    ax.axvline(n_folds, color='red', ls='--', lw=1.2,
               label=f'Todos los folds ({n_folds})')
    ax.legend(); ax.grid(axis='x', ls='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig('estabilidad_7c.png', dpi=150)
    plt.show()

    print("\nArchivos generados:")
    print("  tabla_resultados_7c.png  |  confusion_7clases.png")
    print("  convergencia_7c.png      |  lobo_7clases.png")
    print("  f1_7clases.png           |  estabilidad_7c.png")


if __name__ == '__main__':
    ejecutar_lobo()

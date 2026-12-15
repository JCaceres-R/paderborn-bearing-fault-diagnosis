"""
Entregable 2, experimento E3: CNN con 5 clases, Top-80 F-score.

Se publica con los rodamientos que se usaron en el experimento: KA01 y KI01
(EDM) están incluidos como OR-Grabado e IR, y los excluidos son KA03 y KI05.
Ver el apéndice A de docs/technical_report.md. El mapeo corregido está en
cnn_lobo_v12.py.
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
# CONFIGURACION — 5 clases
#
#   0 = Sano
#   1 = OR-Grabado   (KA01, KA05, KA06; KA01 es EDM segun el dataset)
#   2 = OR-Taladro   (KA07, KA08, KA09)
#   3 = OR-Desgaste  (fatiga real: KA04, KA15, KA16, KA22, KA30)
#   4 = IR           (todos los danos interiores juntos)
#
#   Excluidos: KA03, KI05
# =============================================================================

N_CLASES = 5

NOMBRES_CLASE = {
    0: 'Sano',
    1: 'OR-Grabado',
    2: 'OR-Taladro',
    3: 'OR-Desgaste',
    4: 'IR',
}

EXCLUIDOS = {'KA03', 'KI05'}

ETIQUETA_ROD = {
    # Sano (0)
    'K001': 0, 'K002': 0, 'K003': 0,
    'K004': 0, 'K005': 0, 'K006': 0,
    # OR-Grabado (1)
    'KA05': 1, 'KA01': 1, 'KA06': 1,
    # OR-Taladro (2)
    'KA07': 2, 'KA08': 2, 'KA09': 2,
    # OR-Desgaste (3)
    'KA04': 3, 'KA15': 3, 'KA16': 3, 'KA22': 3, 'KA30': 3,
    # IR — todos juntos (4)
    'KI03': 4, 'KI04': 4, 'KI01': 4, 'KI07': 4, 'KI08': 4,
    'KI14': 4, 'KI16': 4, 'KI17': 4, 'KI18': 4, 'KI21': 4,
}

# ── LOBO: 1 rodamiento de test por fold (5 folds) ────────────────────────────
LOBO_TEST = ['K003', 'KA05', 'KA07', 'KA04', 'KI01']
# Clases:    Sano   OR-Grab OR-Tal  OR-Des  IR

# ── Fijos: nunca son test ─────────────────────────────────────────────────────
TRAIN_FIJO = {
    'Sano':       ['K001', 'K002', 'K004', 'K005', 'K006'],
    'OR-Grabado': ['KA01', 'KA06'],
    'OR-Taladro': ['KA09', 'KA08'],
    'OR-Desgaste':['KA22', 'KA15', 'KA16', 'KA30'],
    'IR':         ['KI03', 'KI07', 'KI04', 'KI08',
                   'KI14', 'KI16', 'KI17', 'KI18', 'KI21'],
}

TODOS_RODS = LOBO_TEST + [r for rods in TRAIN_FIJO.values() for r in rods]

# ── Rutas ─────────────────────────────────────────────────────────────────────
# Por defecto se leen de <repo>/data/processed. Para usar otra carpeta,
# definir la variable de entorno PADERBORN_DATA_DIR.
DATA_DIR   = Path(os.environ.get(
    "PADERBORN_DATA_DIR",
    Path(__file__).resolve().parent.parent / "data" / "processed"))
RUTA_X     = DATA_DIR / "X_feat_crudos.npy"
RUTA_COD   = DATA_DIR / "Y_codigos_crudos.npy"
RUTA_NAMES = DATA_DIR / "feature_names_crudos.npy"

# ── Hiperparametros ───────────────────────────────────────────────────────────
TOP_K      = 80
EPOCAS     = 30
BATCH_SIZE = 256
LR         = 0.001

EXPERIMENTO = "CNN Top-80 | LOBO 5-folds | OR desagregado + IR unificado"


# =============================================================================
# MODELO
# =============================================================================
class CNN1D_Multiclass(nn.Module):
    def __init__(self, n_features=80, num_classes=5, dropout=0.4):
        super().__init__()
        self.conv1 = nn.Conv1d(1,   64, kernel_size=7, padding=3)
        self.bn1   = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(64,  128, kernel_size=5, padding=2)
        self.bn2   = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(2)

        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm1d(256)

        self.conv4 = nn.Conv1d(256, 256, kernel_size=3, padding=1)
        self.bn4   = nn.BatchNorm1d(256)
        self.gap   = nn.AdaptiveAvgPool1d(1)

        self.fc1   = nn.Linear(256, 256)
        self.drop1 = nn.Dropout(dropout)
        self.fc2   = nn.Linear(256, 128)
        self.drop2 = nn.Dropout(dropout * 0.6)
        self.fc3   = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x))); x = self.pool1(x)
        x = F.relu(self.bn2(self.conv2(x))); x = self.pool2(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x))); x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.drop1(F.relu(self.fc1(x)))
        x = self.drop2(F.relu(self.fc2(x)))
        return self.fc3(x)


# =============================================================================
# UTILIDADES
# =============================================================================
def limpiar_global(X, names):
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mask = np.var(X, axis=0) > 1e-15
    return X[:, mask], [n for n, m in zip(names, mask) if m]


def calcular_fpr_por_clase(y_true, y_pred, n_clases=N_CLASES):
    fprs = []
    for c in range(n_clases):
        yt = (np.array(y_true) == c).astype(int)
        yp = (np.array(y_pred) == c).astype(int)
        fp = np.sum((yp == 1) & (yt == 0))
        tn = np.sum((yp == 0) & (yt == 0))
        fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
    return fprs


def construir_folds(rods_presentes):
    todos_validos = [r for r in TODOS_RODS if r in rods_presentes]

    print("\n  Rodamientos en dataset:")
    for r in todos_validos:
        cls = ETIQUETA_ROD.get(r, -1)
        rol = 'TEST ' if r in LOBO_TEST else 'train'
        print(f"    [{rol}] {r:6s} -> clase {cls} ({NOMBRES_CLASE.get(cls,'?')})")

    folds = []
    for i, rod_test in enumerate(LOBO_TEST):
        if rod_test not in rods_presentes:
            print(f"  AVISO: {rod_test} no esta en el dataset -- fold omitido")
            continue
        train_rods = [r for r in todos_validos if r != rod_test]
        cls_test   = ETIQUETA_ROD[rod_test]

        clases_en_train = set(ETIQUETA_ROD[r] for r in train_rods)
        clases_faltantes = set(range(N_CLASES)) - clases_en_train
        if clases_faltantes:
            nombres_falt = [NOMBRES_CLASE[c] for c in clases_faltantes]
            print(f"  AVISO Fold {i+1}: clases sin train: {nombres_falt}")

        folds.append({
            'fold_id':    i + 1,
            'test':       rod_test,
            'train':      train_rods,
            'clase_test': cls_test,
        })
        print(f"  Fold {i+1:02d}: test={rod_test} ({NOMBRES_CLASE[cls_test]:12s}) "
              f"| train={len(train_rods)} rodamientos")

    return folds


# =============================================================================
# TABLA DE RESULTADOS
# =============================================================================
def graficar_tabla_resultados(metricas_globales, nombre_exp, n_folds,
                               guardar='tabla_resultados.png'):
    nombres_cls = [NOMBRES_CLASE[i] for i in range(N_CLASES)]

    BG_HEADER = '#1a3a5c'; BG_EXP   = '#1e2d40'
    BG_ROW_1  = '#1e2d40'; BG_ROW_2 = '#243448'
    FG_HEADER = '#00d4ff'; FG_WHITE = '#ffffff'; FG_LIGHT = '#cce8ff'

    cols       = ['Experimento', 'Clase', 'Accuracy', 'Precision',
                  'Sensibilidad', 'F1-Score', 'T. Error', 'FPR']
    col_widths = [0.16, 0.13, 0.09, 0.10, 0.12, 0.10, 0.10, 0.10]

    row_h  = 0.52
    n_rows = 1 + N_CLASES
    fig_h  = row_h * n_rows + 0.6

    fig, ax = plt.subplots(figsize=(15, fig_h))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    fig.patch.set_facecolor('#0d1b2a')

    x_starts   = np.cumsum([0] + col_widths[:-1])
    row_height = 1.0 / (n_rows + 0.5)

    def draw_cell(ax, x, y, w, h, text, bg, fg, fontsize=9, bold=False):
        rect = mpatches.FancyBboxPatch(
            (x+0.003, y-h+0.008), w-0.006, h-0.01,
            boxstyle="round,pad=0.005", linewidth=0, facecolor=bg, zorder=1)
        ax.add_patch(rect)
        ax.text(x+w/2, y-h/2, text, ha='center', va='center',
                fontsize=fontsize, color=fg,
                fontweight='bold' if bold else 'normal', zorder=2)

    y_hdr = 1.0
    for j, (col, w) in enumerate(zip(cols, col_widths)):
        draw_cell(ax, x_starts[j], y_hdr, w, row_height,
                  col, BG_HEADER, FG_HEADER, fontsize=9.5, bold=True)

    acc_g  = metricas_globales['acc_global']
    prec   = metricas_globales['precision_por_clase']
    rec    = metricas_globales['recall_por_clase']
    f1c    = metricas_globales['f1_por_clase']
    fpr    = metricas_globales['fpr_por_clase']
    f1_mac = metricas_globales['f1_macro']

    for ci, cls_name in enumerate(nombres_cls):
        y_row = y_hdr - (ci+1) * row_height
        bg    = BG_ROW_1 if ci % 2 == 0 else BG_ROW_2

        if ci == 0:
            draw_cell(ax, x_starts[0], y_hdr-row_height, col_widths[0],
                      row_height*N_CLASES,
                      f"{nombre_exp}\n({n_folds} folds)",
                      BG_EXP, FG_LIGHT, fontsize=7.5)
            draw_cell(ax, x_starts[2], y_hdr-row_height, col_widths[2],
                      row_height*N_CLASES,
                      f"{acc_g:.3f}", BG_EXP, FG_WHITE, fontsize=9)
            draw_cell(ax, x_starts[5], y_hdr-row_height, col_widths[5],
                      row_height*N_CLASES,
                      f"{f1_mac:.3f}", BG_EXP, FG_WHITE, fontsize=9)

        draw_cell(ax, x_starts[1], y_row, col_widths[1], row_height,
                  cls_name, bg, FG_WHITE, fontsize=8)
        draw_cell(ax, x_starts[3], y_row, col_widths[3], row_height,
                  f"{prec[ci]:.3f}", bg, FG_WHITE, fontsize=9)
        draw_cell(ax, x_starts[4], y_row, col_widths[4], row_height,
                  f"{rec[ci]:.3f}", bg, FG_WHITE, fontsize=9)
        draw_cell(ax, x_starts[6], y_row, col_widths[6], row_height,
                  f"{1-rec[ci]:.3f}", bg, FG_WHITE, fontsize=9)
        draw_cell(ax, x_starts[7], y_row, col_widths[7], row_height,
                  f"{fpr[ci]:.3f}", bg, FG_WHITE, fontsize=9)

    plt.tight_layout(pad=0.1)
    plt.savefig(guardar, dpi=180, bbox_inches='tight', facecolor='#0d1b2a')
    plt.show()
    print(f"  Tabla guardada: {guardar}")


# =============================================================================
# LOBO PRINCIPAL
# =============================================================================
def ejecutar_lobo():
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_pin = torch.cuda.is_available()
    print(f"\nDispositivo: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ── Cargar ────────────────────────────────────────────────────────────────
    print("\nCargando datos...")
    X_all  = np.load(RUTA_X).astype(np.float32)
    Y_cod  = np.load(RUTA_COD, allow_pickle=True)
    names  = list(np.load(RUTA_NAMES, allow_pickle=True))
    print(f"  Shape original: {X_all.shape}")

    # ── Excluir EDM ───────────────────────────────────────────────────────────
    mask_excluir = np.isin(Y_cod, list(EXCLUIDOS))
    if mask_excluir.sum() > 0:
        print(f"  Excluyendo {mask_excluir.sum()} ventanas de {EXCLUIDOS} (EDM)")
        X_all = X_all[~mask_excluir]
        Y_cod = Y_cod[~mask_excluir]

    # ── Reasignar etiquetas ───────────────────────────────────────────────────
    Y_cls = np.array([ETIQUETA_ROD.get(str(r), -1) for r in Y_cod], dtype=np.int64)
    mask_inv = Y_cls == -1
    if mask_inv.sum() > 0:
        print(f"  AVISO: {mask_inv.sum()} muestras sin mapeo -- se excluyen")
        X_all = X_all[~mask_inv]
        Y_cod = Y_cod[~mask_inv]
        Y_cls = Y_cls[~mask_inv]

    print(f"\n  Distribucion final de clases:")
    for c in range(N_CLASES):
        n = (Y_cls == c).sum()
        rods_c = sorted([r for r, cl in ETIQUETA_ROD.items() if cl == c])
        print(f"    Clase {c} ({NOMBRES_CLASE[c]:14s}): {n:6d} ventanas  {rods_c}")

    # ── Limpieza ──────────────────────────────────────────────────────────────
    X_all, names_clean = limpiar_global(X_all, names)
    n_feat = X_all.shape[1]
    print(f"\n  Shape limpio: {X_all.shape}  |  TOP-K: {TOP_K}")

    # ── Construir folds ───────────────────────────────────────────────────────
    rods_presentes = set(np.unique(Y_cod))
    folds   = construir_folds(rods_presentes)
    n_folds = len(folds)

    if n_folds == 0:
        print("ERROR: No hay folds disponibles.")
        return

    print(f"\nConfig: {EPOCAS} epocas | batch={BATCH_SIZE} | lr={LR} | top-k={TOP_K}\n")

    # ── Estructuras de resultados ─────────────────────────────────────────────
    resultados_train   = []
    resultados_test    = []
    f1_por_fold        = []
    todas_preds        = []
    todas_etiquetas    = []
    historial_loss     = []
    votos_features     = np.zeros(n_feat, dtype=int)
    etiquetas_por_eval = []
    prec_por_fold      = []
    rec_por_fold       = []
    fpr_por_fold       = []

    # ── Loop LOBO ─────────────────────────────────────────────────────────────
    for fold_info in tqdm(folds, desc="LOBO"):
        fold_id    = fold_info['fold_id']
        rod_test   = fold_info['test']
        train_rods = fold_info['train']
        cls_test   = fold_info['clase_test']

        mask_train = np.isin(Y_cod, train_rods)
        X_tr_raw   = X_all[mask_train]
        Y_tr_np    = Y_cls[mask_train]

        if len(X_tr_raw) == 0:
            tqdm.write(f"  [Fold {fold_id}] Sin muestras de train -- skipped")
            continue

        clases_presentes = np.unique(Y_tr_np)
        tqdm.write(
            f"\n  [Fold {fold_id:02d}] Test: {rod_test} ({NOMBRES_CLASE[cls_test]:12s}) "
            f"|  Train: {len(X_tr_raw)} muestras  "
            f"|  Clases: {clases_presentes.tolist()}"
        )

        # Seleccion top-k
        f_scores, _ = f_classif(X_tr_raw, Y_tr_np)
        f_scores     = np.nan_to_num(f_scores)
        top_idx      = np.argsort(f_scores)[::-1][:TOP_K]
        X_tr_k       = X_tr_raw[:, top_idx]
        votos_features[top_idx] += 1

        # Escalado
        scaler  = RobustScaler()
        X_tr_sc = scaler.fit_transform(X_tr_k).astype(np.float32)

        # Tensores
        X_tr_t = torch.tensor(X_tr_sc[:, np.newaxis, :])
        Y_tr_t = torch.tensor(Y_tr_np, dtype=torch.long)

        # Class weights
        pesos_np   = compute_class_weight('balanced', classes=clases_presentes, y=Y_tr_np)
        pesos_full = np.ones(N_CLASES, dtype=np.float32)
        for c, p in zip(clases_presentes, pesos_np):
            pesos_full[c] = p
        pesos_t = torch.tensor(pesos_full).to(device)

        train_ld = DataLoader(TensorDataset(X_tr_t, Y_tr_t),
                              batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
                              pin_memory=use_pin, num_workers=0)

        # Modelo
        modelo      = CNN1D_Multiclass(n_features=TOP_K, num_classes=N_CLASES).to(device)
        criterio    = nn.CrossEntropyLoss(weight=pesos_t)
        optimizador = optim.AdamW(modelo.parameters(), lr=LR, weight_decay=1e-4)
        scheduler   = optim.lr_scheduler.CosineAnnealingLR(
                          optimizador, T_max=EPOCAS, eta_min=1e-5)

        # Entrenamiento
        modelo.train()
        loss_fold = []
        for epoca in tqdm(range(EPOCAS),
                          desc=f"    Fold {fold_id:02d} entrenando", leave=False):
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

        # Evaluacion train
        modelo.eval()
        cor_tr = tot_tr = 0
        with torch.no_grad():
            for bx, by in train_ld:
                p = torch.argmax(modelo(bx.to(device)), dim=1)
                cor_tr += (p == by.to(device)).sum().item()
                tot_tr += by.size(0)
        acc_train = 100 * cor_tr / tot_tr

        # Evaluacion test
        mask_rod  = (Y_cod == rod_test)
        X_rod_raw = X_all[mask_rod]
        Y_rod_np  = Y_cls[mask_rod]

        if len(X_rod_raw) == 0:
            tqdm.write(f"    [{rod_test}] sin muestras -- skipped")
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
            f1_rod  = f1_score(Y_rod_np, preds_rod, average='macro', zero_division=0)
            prec_f  = precision_score(Y_rod_np, preds_rod, average=None,
                                      labels=list(range(N_CLASES)), zero_division=0)
            rec_f   = recall_score(Y_rod_np, preds_rod, average=None,
                                   labels=list(range(N_CLASES)), zero_division=0)
            fpr_f   = calcular_fpr_por_clase(Y_rod_np, preds_rod)

            resultados_test.append(acc_rod)
            f1_por_fold.append(f1_rod)
            prec_por_fold.append(prec_f)
            rec_por_fold.append(rec_f)
            fpr_por_fold.append(fpr_f)
            etiquetas_por_eval.append(rod_test)

            tqdm.write(f"    [{rod_test}] Acc {acc_rod:5.1f}%  F1 {f1_rod:.3f}")

        resultados_train.append(acc_train)
        tqdm.write(f"  [Fold {fold_id:02d}] Train {acc_train:5.1f}%")

        del modelo, X_tr_t, Y_tr_t, train_ld
        torch.cuda.empty_cache()

    # ── Resumen global ────────────────────────────────────────────────────────
    n_completados = len(resultados_test)
    target_names  = [NOMBRES_CLASE[i] for i in range(N_CLASES)]

    acc_global  = np.mean(np.array(todas_preds) == np.array(todas_etiquetas))
    f1_global   = f1_score(todas_etiquetas, todas_preds, average='macro', zero_division=0)
    prec_global = precision_score(todas_etiquetas, todas_preds, average=None,
                                  labels=list(range(N_CLASES)), zero_division=0)
    rec_global  = recall_score(todas_etiquetas, todas_preds, average=None,
                               labels=list(range(N_CLASES)), zero_division=0)
    f1_por_cls  = f1_score(todas_etiquetas, todas_preds, average=None,
                           labels=list(range(N_CLASES)), zero_division=0)
    fpr_global  = calcular_fpr_por_clase(todas_etiquetas, todas_preds)

    print(f"\n{'='*70}")
    print(f"  CNN 1D Top-{TOP_K} | {len(resultados_train)} entrenamientos "
          f"| {n_completados} evaluaciones")
    print(f"  Rodamientos evaluados : {etiquetas_por_eval}")
    print(f"  Acc. Train media      : "
          f"{np.mean(resultados_train):.2f}% +/- {np.std(resultados_train):.2f}%")
    print(f"  Acc. LOBO  media      : "
          f"{np.mean(resultados_test):.2f}%  +/- {np.std(resultados_test):.2f}%")
    print(f"  Macro-F1  media       : "
          f"{np.mean(f1_por_fold):.4f} +/- {np.std(f1_por_fold):.4f}")
    print(f"  Macro-F1  global      : {f1_global:.4f}")
    print(f"{'='*70}\n")
    print(classification_report(todas_etiquetas, todas_preds,
                                 target_names=target_names, digits=4))

    metricas_globales = {
        'acc_global':          acc_global,
        'precision_por_clase': prec_global,
        'recall_por_clase':    rec_global,
        'f1_por_clase':        f1_por_cls,
        'fpr_por_clase':       fpr_global,
        'f1_macro':            f1_global,
    }

    # ── FIGURA 1: Tabla ───────────────────────────────────────────────────────
    graficar_tabla_resultados(metricas_globales, EXPERIMENTO,
                               n_completados, 'tabla_resultadosB.png')

    # ── FIGURA 2: Confusion ───────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 7))
    cm = confusion_matrix(todas_etiquetas, todas_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=target_names, yticklabels=target_names)
    ax.set_title(
        f'Confusion LOBO -- CNN Top-{TOP_K} | 5 clases ({n_completados} folds)',
        fontweight='bold')
    ax.set_ylabel('Etiqueta Real'); ax.set_xlabel('Prediccion')
    plt.xticks(rotation=25, ha='right'); plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_modeloAB.png', dpi=150); plt.show()

    # ── FIGURA 3: Convergencia ────────────────────────────────────────────────
    if historial_loss:
        lp = np.mean(historial_loss, axis=0)
        ls = np.std(historial_loss, axis=0)
        ep = range(1, EPOCAS+1)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(ep, lp, '#2196F3', lw=2, label='Loss promedio')
        ax.fill_between(ep, lp-ls, lp+ls, alpha=0.2, color='#2196F3',
                        label='Desv. std')
        ax.set_title(f'Convergencia -- CNN Top-{TOP_K} ({n_completados} folds)',
                     fontweight='bold')
        ax.set_xlabel('Epoca'); ax.set_ylabel('Cross-Entropy Loss')
        ax.legend(); ax.grid(ls='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig('convergencia_modeloAB.png', dpi=150); plt.show()

    # ── FIGURA 4: Accuracy por rodamiento ─────────────────────────────────────
    # Azul=Sano, Verde=OR-Grab, Cian=OR-Tal, Naranja=OR-Des, Rojo=IR
    color_clase = {0: '#42A5F5', 1: '#66BB6A', 2: '#26C6DA',
                   3: '#FFA726', 4: '#EF5350'}
    colores_bar = [color_clase[ETIQUETA_ROD[r]] for r in etiquetas_por_eval]

    fig, ax = plt.subplots(figsize=(max(10, len(etiquetas_por_eval)*2), 5))
    ax.bar(etiquetas_por_eval, resultados_test, color=colores_bar,
           edgecolor='white', linewidth=0.8)
    ax.axhline(np.mean(resultados_test), color='black', ls='-', lw=1.8,
               label=f'Media LOBO {np.mean(resultados_test):.1f}%')
    ax.axhline(100/N_CLASES, color='#B71C1C', ls=':', lw=1.5,
               label=f'Azar ({100/N_CLASES:.1f}%)')
    ax.set_ylim(0, 115)
    ax.set_ylabel('Accuracy LOBO (%)')
    ax.set_xlabel('Rodamiento evaluado')
    ax.set_title(
        f'CNN Top-{TOP_K} -- Accuracy por rodamiento ({n_completados} folds LOBO)\n'
        'Azul=Sano | Verde=OR-Grab | Cian=OR-Tal | Naranja=OR-Des | Rojo=IR',
        fontweight='bold')
    ax.legend(fontsize=9); ax.tick_params(axis='x', rotation=15)
    for i, v in enumerate(resultados_test):
        ax.text(i, v+1.5, f'{v:.1f}%', ha='center',
                fontsize=9.5, fontweight='bold')
    plt.tight_layout()
    plt.savefig('lobo_modeloAB.png', dpi=150); plt.show()

    # ── FIGURA 5: F1 por rodamiento ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(max(10, len(etiquetas_por_eval)*2), 4))
    ax.bar(etiquetas_por_eval, f1_por_fold, color=colores_bar,
           edgecolor='white', linewidth=0.8)
    ax.axhline(np.mean(f1_por_fold), color='black', ls='-', lw=1.8,
               label=f'Media F1 {np.mean(f1_por_fold):.3f}')
    ax.axhline(1/N_CLASES, color='#B71C1C', ls=':', lw=1.5,
               label=f'Azar ({1/N_CLASES:.3f})')
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Macro-F1'); ax.set_xlabel('Rodamiento evaluado')
    ax.set_title(
        f'CNN Top-{TOP_K} -- Macro-F1 por rodamiento ({n_completados} folds)',
        fontweight='bold')
    ax.legend(fontsize=9); ax.tick_params(axis='x', rotation=15)
    for i, v in enumerate(f1_por_fold):
        ax.text(i, v+0.015, f'{v:.3f}', ha='center',
                fontsize=9.5, fontweight='bold')
    plt.tight_layout()
    plt.savefig('f1_modeloAB.png', dpi=150); plt.show()

    # ── FIGURA 6: Estabilidad de features ────────────────────────────────────
    top_vot = np.argsort(votos_features)[::-1][:25]
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.barh(range(25), votos_features[top_vot][::-1],
            color='#5C6BC0', edgecolor='white')
    ax.set_yticks(range(25))
    ax.set_yticklabels([names_clean[i] for i in top_vot[::-1]], fontsize=8)
    ax.set_xlabel(f'Folds donde aparece en Top-{TOP_K} (max {n_folds})')
    ax.set_title(
        f'Estabilidad de features -- Top-{TOP_K} a lo largo de {n_folds} folds',
        fontweight='bold')
    ax.axvline(n_folds, color='red', ls='--', lw=1.2,
               label=f'Presente en todos los folds ({n_folds})')
    ax.legend(); ax.grid(axis='x', ls='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig('estabilidad_modeloAB.png', dpi=150); plt.show()

    print("\nArchivos guardados:")
    print("  tabla_resultadosB.png")
    print("  confusion_modeloAB.png  | convergencia_modeloAB.png")
    print("  lobo_modeloAB.png       | f1_modeloAB.png")
    print("  estabilidad_modeloAB.png")


if __name__ == '__main__':
    ejecutar_lobo()

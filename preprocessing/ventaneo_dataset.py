"""
ventaneo_dataset.py
===================
Genera las ventanas de 4096 muestras del Entregable 1 directamente desde los
archivos .mat del dataset Paderborn.

Reúne en un solo paso los dos scripts originales del proyecto (consolidación de
los .mat y ventaneo). No crea el tensor intermedio con las señales completas y
escribe la salida en disco a medida que avanza, para no cargarla en memoria.

Por defecto usa los 15 rodamientos del Entregable 1 (los únicos que leen los
modelos) y TODAS las condiciones de operación que haya en la carpeta, igual que
en los experimentos: tres a 1500 rpm (N15_*) y una a 900 rpm (N09_*).

Uso (desde la raíz del repositorio):
    python preprocessing/ventaneo_dataset.py                        # E2 y E3
    python preprocessing/ventaneo_dataset.py --overlap 0.25         # E5
    python preprocessing/ventaneo_dataset.py --overlap 0.25 --canales fusion   # E6
    python preprocessing/ventaneo_dataset.py --condicion N15_M07_F10

Salida en <repo>/data/processed (o PADERBORN_DATA_DIR):
    corriente: X_ventanas_4096.npy         (N, 2, 4096) y Y_ventanas_4096.npy
    fusion   : X_ventanas_4096_fusion.npy  (N, 3, 4096) y Y_ventanas_4096_fusion.npy
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import scipy.io as sio
from tqdm import tqdm

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
# Entrada: .mat en <repo>/data/raw (o PADERBORN_RAW_DIR).
# Salida:  .npy en <repo>/data/processed (o PADERBORN_DATA_DIR).
REPO         = Path(__file__).resolve().parent.parent
RUTA_DATASET = Path(os.environ.get("PADERBORN_RAW_DIR",  REPO / "data" / "raw"))
RUTA_SALIDA  = Path(os.environ.get("PADERBORN_DATA_DIR", REPO / "data" / "processed"))

TAMANO_VENTANA = 4096   # muestras (64 ms a 64 kHz)

CANALES = {
    'corriente': ['phase_current_1', 'phase_current_2'],
    'fusion':    ['phase_current_1', 'phase_current_2', 'vibration_1'],
}

# Rodamientos del Entregable 1 (Tabla 10 de Lessmeier et al.)
RODAMIENTOS_TABLA_10 = [
    'K001', 'K002', 'K003', 'K004', 'K005',
    'KA04', 'KA15', 'KA16', 'KA22', 'KA30',
    'KI04', 'KI14', 'KI16', 'KI18', 'KI21',
]


# =============================================================================
# LECTURA
# =============================================================================
def leer_canales(ruta, canales):
    """Devuelve la lista de señales pedidas, o None si falta alguna."""
    mat   = sio.loadmat(ruta, squeeze_me=True, struct_as_record=False)
    clave = ruta.stem if ruta.stem in mat else \
        next(k for k in mat if not k.startswith('__'))

    encontrados = {}
    for canal in mat[clave].Y:
        nombre = str(getattr(canal, 'Name', '')).lower()
        for pedido in canales:
            if pedido in nombre:
                encontrados[pedido] = np.asarray(canal.Data, dtype=np.float32)
    if len(encontrados) < len(canales):
        return None
    return [encontrados[c] for c in canales]


def listar_archivos(ruta_base, condicion, todos):
    """Archivos .mat con nombre <N>_<M>_<F>_<rodamiento>_<n>.mat."""
    archivos = []
    for ruta in sorted(ruta_base.rglob('*.mat')):
        partes = ruta.stem.split('_')
        if len(partes) < 5:
            continue
        if condicion and '_'.join(partes[:3]) != condicion:
            continue
        if not todos and partes[3] not in RODAMIENTOS_TABLA_10:
            continue
        archivos.append(ruta)
    return archivos


# =============================================================================
# VENTANEO
# =============================================================================
def ventanear(ruta_base, ruta_salida, overlap, modo, condicion=None, todos=False):
    canales  = CANALES[modo]
    salto    = int(TAMANO_VENTANA * (1 - overlap))
    archivos = listar_archivos(ruta_base, condicion, todos)
    if not archivos:
        sys.exit(f"No se encontraron archivos .mat válidos en: {ruta_base}")

    # ── Paso 1: longitud mínima, para que todos aporten las mismas ventanas ──
    validos, omitidos, longitud = [], [], None
    for ruta in tqdm(archivos, desc="Paso 1/2: revisando"):
        try:
            senales = leer_canales(ruta, canales)
        except Exception as error:
            omitidos.append(f"{ruta.name}: {error}")
            continue
        if senales is None:
            omitidos.append(f"{ruta.name}: falta algún canal")
            continue
        minimo   = min(len(s) for s in senales)
        longitud = minimo if longitud is None else min(longitud, minimo)
        validos.append(ruta)

    if omitidos:
        print(f"\nArchivos omitidos: {len(omitidos)}")
        for linea in omitidos[:10]:
            print(f"  {linea}")
    if not validos or longitud < TAMANO_VENTANA:
        sys.exit("No hay señales suficientemente largas para formar ventanas.")

    por_archivo = (longitud - TAMANO_VENTANA) // salto + 1
    total       = por_archivo * len(validos)
    forma       = (total, len(canales), TAMANO_VENTANA)
    bytes_x     = int(np.prod(forma, dtype=np.int64)) * 4

    condiciones = ['_'.join(r.stem.split('_')[:3]) for r in validos]
    print(f"\nArchivos: {len(validos)}  |  longitud común: {longitud} muestras")
    for cond in sorted(set(condiciones)):
        print(f"  {cond}: {condiciones.count(cond)} archivos")
    print(f"Ventanas: {total:,} ({por_archivo} por archivo, salto {salto})")
    print(f"Tamaño en disco: {bytes_x / 1e9:.2f} GB")

    ruta_salida.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ruta_salida).free < bytes_x:
        sys.exit("No hay espacio suficiente en disco para la salida.")

    # ── Paso 2: escribir las ventanas directamente en disco ──────────────────
    sufijo = '' if modo == 'corriente' else '_fusion'
    ruta_x = ruta_salida / f'X_ventanas_{TAMANO_VENTANA}{sufijo}.npy'
    ruta_y = ruta_salida / f'Y_ventanas_{TAMANO_VENTANA}{sufijo}.npy'

    X = np.lib.format.open_memmap(ruta_x, mode='w+', dtype=np.float32, shape=forma)
    Y = []
    i = 0
    for ruta in tqdm(validos, desc="Paso 2/2: ventaneando"):
        senal = np.stack([s[:longitud] for s in leer_canales(ruta, canales)])
        for inicio in range(0, longitud - TAMANO_VENTANA + 1, salto):
            X[i] = senal[:, inicio:inicio + TAMANO_VENTANA]
            i += 1
        Y.extend([ruta.stem] * por_archivo)
    X.flush()
    np.save(ruta_y, np.array(Y))

    print(f"\nGuardado: {ruta_x}  {forma}")
    print(f"Guardado: {ruta_y}  ({len(Y)},)")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Ventaneo del dataset Paderborn (Entregable 1)')
    ap.add_argument('--overlap', type=float, choices=[0.0, 0.25, 0.5], default=0.5,
                    help='solapamiento entre ventanas (por defecto 0.5)')
    ap.add_argument('--canales', choices=list(CANALES), default='corriente',
                    help='corriente = C1 + C2; fusion = C1 + C2 + vibración')
    ap.add_argument('--condicion', default=None,
                    help='procesar solo una condición, p. ej. N15_M07_F10 '
                         '(por defecto, todas)')
    ap.add_argument('--todos', action='store_true',
                    help='usar todos los rodamientos, no solo los 15 del Entregable 1')
    args = ap.parse_args()

    ventanear(RUTA_DATASET, RUTA_SALIDA, args.overlap, args.canales,
              args.condicion, args.todos)

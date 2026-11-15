# Data

Los archivos de datos (`.mat` y `.npy`) no están versionados por su tamaño (~4 GB).

## Descarga del dataset original

1. Descargar el dataset desde el [Paderborn University Bearing DataCenter](https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter). También hay un [mirror en Kaggle](https://www.kaggle.com/datasets/dippatel03/paderborn-db).
2. Descargar los rodamientos que se listan en la sección 2.2 del [informe técnico](../docs/technical_report.md#22-bearings-used).
3. Filtrar las mediciones a 1500 RPM y excluir los rodamientos KB (daño mixto).
4. Colocar los archivos `.mat` en `data/raw/`.

## Archivos esperados en `data/processed/`

Los scripts leen por defecto desde `data/processed/`. Para usar otra carpeta, define la variable de entorno `PADERBORN_DATA_DIR`:

```bash
# Linux / macOS
export PADERBORN_DATA_DIR=/ruta/a/los/npy

# Windows (PowerShell)
$env:PADERBORN_DATA_DIR = "C:\ruta\a\los\npy"
```

**Entregable 1 — señal cruda** (lo usa `models/mcsa_cnn_fft.py`):

| Archivo | Contenido |
|---------|-----------|
| `X_ventanas_4096.npy` | `(N, C, 4096)` ventanas de señal, una fila por ventana |
| `Y_ventanas_4096.npy` | `(N,)` nombre de la medición de origen; el código del rodamiento es el 4.º campo separado por `_` (p. ej. `N15_M07_F10_K001_1` → `K001`) |

**Entregable 2 — features** (lo usan `models/cnn_lobo_v12.py`, `models/cnn_lobo_v13.py` y `som/som_paderborn_v3.py`):

| Archivo | Contenido |
|---------|-----------|
| `X_feat_crudos.npy` | `(N, 272)` matriz de features |
| `Y_codigos_crudos.npy` | `(N,)` código del rodamiento de cada ventana (p. ej. `K001`, `KA04`) |
| `feature_names_crudos.npy` | `(272,)` nombres de las features |
| `Y_labels_crudos.npy` | `(N,)` etiquetas (los scripts actuales no lo usan: derivan la clase del código del rodamiento) |

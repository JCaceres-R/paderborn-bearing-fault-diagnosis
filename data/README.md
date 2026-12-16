# Data

Los archivos de datos (`.mat` y `.npy`) no están versionados por su tamaño: el dataset original ocupa unos 20 GB y las ventanas del Entregable 1, varios GB más.

## Descarga del dataset original

1. Descargar el dataset desde el [Paderborn University Bearing DataCenter](https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter). También hay un [mirror en Kaggle](https://www.kaggle.com/datasets/dippatel03/paderborn-db).
2. Descargar los rodamientos que se listan en la sección 2.2 del [informe técnico](../docs/technical_report.md#22-bearings-used).
3. Colocar los archivos `.mat` en `data/raw/` (se buscan también en subcarpetas). Los rodamientos KB (daño mixto) no se usan.

Los experimentos usaron las cuatro condiciones de operación del dataset, sin separarlas: tres a 1500 rpm (`N15_M07_F10`, `N15_M01_F10` y `N15_M07_F04`) y una a 900 rpm (`N09_M07_F10`).

## Generar los archivos procesados

Desde la raíz del repositorio, con las dependencias de `requirements.txt` instaladas:

```bash
# Entregable 1: ventanas de 4096 muestras
python preprocessing/ventaneo_dataset.py                                   # E2 y E3 (50 % de solapamiento)
python preprocessing/ventaneo_dataset.py --overlap 0.25                    # E5
python preprocessing/ventaneo_dataset.py --overlap 0.25 --canales fusion   # E6

# Entregable 2: matriz de 272 características
python preprocessing/extractor_features.py
```

| Salida | Tamaño aproximado con el dataset completo |
|--------|-------------------------------------------|
| Ventanas de corriente, 50 % de solapamiento | 4,8 GB |
| Ventanas de corriente, 25 % de solapamiento | 3,2 GB |
| Ventanas de corriente + vibración, 25 % | 4,8 GB |
| Matriz de características | 160 MB |

Los comandos de E2/E3 y E5 escriben los mismos archivos: el segundo reemplaza al primero. Para ocupar menos espacio, `--condicion N15_M07_F10` procesa una sola condición (la cuarta parte de los datos), pero los resultados ya no serían comparables con los del informe. El script del Entregable 2 no guarda las ventanas, así que no necesita ese espacio.

Los `.mat` se leen de `data/raw/`; para usar otra carpeta, define `PADERBORN_RAW_DIR`.

## Archivos esperados en `data/processed/`

Los scripts leen por defecto desde `data/processed/`. Para usar otra carpeta, define la variable de entorno `PADERBORN_DATA_DIR`:

```bash
# Linux / macOS
export PADERBORN_DATA_DIR=/ruta/a/los/npy

# Windows (PowerShell)
$env:PADERBORN_DATA_DIR = "C:\ruta\a\los\npy"
```

**Entregable 1 — señal cruda** (lo usa `models/mcsa_cnn_fft.py`; `models/mcsa_cnn_fft_3canales.py` usa los mismos archivos con el sufijo `_fusion` y 3 canales):

| Archivo | Contenido |
|---------|-----------|
| `X_ventanas_4096.npy` | `(N, C, 4096)` ventanas de señal, una fila por ventana |
| `Y_ventanas_4096.npy` | `(N,)` nombre de la medición de origen; el código del rodamiento es el 4.º campo separado por `_` (p. ej. `N15_M07_F10_K001_1` → `K001`) |

**Entregable 2 — features** (lo usan los scripts `models/cnn_lobo_*.py` y `som/som_paderborn_v3.py`):

| Archivo | Contenido |
|---------|-----------|
| `X_feat_crudos.npy` | `(N, 272)` matriz de features |
| `Y_codigos_crudos.npy` | `(N,)` código del rodamiento de cada ventana (p. ej. `K001`, `KA04`) |
| `feature_names_crudos.npy` | `(272,)` nombres de las features |
| `Y_labels_crudos.npy` | `(N,)` etiquetas (los scripts actuales no lo usan: derivan la clase del código del rodamiento) |
| `Y_condicion_crudos.npy` | `(N,)` condición de operación (p. ej. `N09_M07_F10`); los modelos no lo usan, sirve para separar por velocidad |

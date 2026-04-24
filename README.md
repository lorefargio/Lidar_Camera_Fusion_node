# Formula Student: Lidar-Camera Fusion Node (Thesis Project)

![ROS 2](https://img.shields.io/badge/ros2-humble-blue.svg)
![Language](https://img.shields.io/badge/language-C%2B%2B-green.svg)
![License](https://img.shields.io/badge/license-Apache%202.0-orange.svg)

Questo pacchetto implementa un nodo di fusione sensoriale ad alte prestazioni progettato per veicoli Formula Student Driverless. Il sistema integra i dati geometrici di un LiDAR e i dati semantici di una Camera (ZED) per identificare con precisione la posizione e il colore dei coni del tracciato.

## 🚀 Caratteristiche Principali

- **Zero-Copy IPC:** Utilizza i ROS 2 Components per scambiare puntatori alla memoria anziché copiare dati pesanti (come le maschere immagini), riducendo drasticamente la latenza.
- **Proiezione Vettorizzata (SIMD):** Sfrutta la libreria Eigen con ottimizzazioni AVX/SSE per proiettare migliaia di punti in meno di 1 millisecondo.
- **Sincronizzazione Temporale:** Gestisce il disallineamento temporale (jitter) tra i sensori tramite la politica `ApproximateTime` sui timestamp hardware.
- **Real-Time Deterministic:** Implementa una strategia "Zero-Allocation" per evitare il jitter causato dall'allocatore di memoria del sistema operativo durante la corsa.

## 📂 Struttura del Progetto

```text
Lidar_Camera_Fusion_node/
├── CMakeLists.txt
├── package.xml
├── include/                # Header files del nodo di fusione
├── src/                    # Implementazione C++
├── launch/                 # File di lancio Python (supporto Rosbag)
├── thesis_docs/            # Documentazione dettagliata per la tesi di laurea
└── submodules/             # Nodi di detection (Lidar e Camera) come sottomoduli
```

## 🛠️ Requisiti

- **ROS 2 Humble** (Ubuntu 22.04)
- **Eigen3**
- **OpenCV**
- **PCL (Point Cloud Library)**
- **cv_bridge**

## 📥 Installazione

Per scaricare il progetto completo di tutti i sottomoduli di percezione:

```bash
git clone --recursive https://github.com/tuo_username/Lidar_Camera_Fusion_node.git
cd Lidar_Camera_Fusion_node
```

Se hai già clonato la repository senza i sottomoduli, puoi caricarli con:
```bash
git submodule update --init --recursive
```

## 🏗️ Build

All'interno del tuo workspace ROS 2:

```bash
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
```

## 🏁 Utilizzo

Il file di lancio è configurato per essere flessibile. Puoi lanciare il sistema con sensori reali o tramite rosbag.

### Esecuzione con Rosbag:
```bash
ros2 launch lidar_camera_fusion_node fusion_launch.py use_bag:=true bag_path:=/percorso/alla/bag
```

### Configurazione Calibrazione:
I parametri estrinseci (posizione relativa Lidar-Camera) possono essere modificati direttamente in `launch/fusion_launch.py` o tramite file YAML.

---

## 📘 Documentazione di Tesi

Per una spiegazione approfondita delle scelte architetturali e matematiche, consulta la cartella `thesis_docs/`:
1. [Build & Components](thesis_docs/step1_build_config.md)
2. [Sincronizzazione Temporale](thesis_docs/step2_temporal_sync.md)
3. [Matematica di Proiezione](thesis_docs/step3_spatial_math.md)
4. [Ottimizzazioni SIMD](thesis_docs/step4_vectorized_projection.md)
5. [Logica Semantica](thesis_docs/step5_mask_sampling.md)
6. [Determinismo Real-Time](thesis_docs/step6_zero_allocation.md)
7. [Integrazione Calibrazione](thesis_docs/step7_calibration_integration.md)

---

## 🎓 Autore
**Tuo Nome** - Progetto di Tesi di Laurea in Ingegneria.
Facoltà di Ingegneria, [Nome Università].

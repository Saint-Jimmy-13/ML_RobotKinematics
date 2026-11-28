# Third-Party Notices and License Scope

## 1. Original Work (MIT License)

The MIT License in `LICENSE` applies to the original work authored by Christian Pizzuti in this repository, including:
- `robot_kinematics.py`
- `notebooks/robot_kinematics.ipynb`
- `report/Robot_Kinematics_Report.pdf`
- `Dockerfile`, `requirements.txt`, `README.md`
- `data/`, `models/`, `results/`, `figures/`

## 2. Gymnasium / MuJoCo Reacher Portions (MIT License)

`envs/reacher_v6.py`, `envs/reacher3_v6.py`, and `envs/assets/reacher.xml` incorporate environment code and XML definitions derived from Farama Gymnasium's `Reacher` environment (`__credits__ = ["Kallinteris-Andreas"]`), which is distributed under the MIT License by the Farama Foundation / Gymnasium contributors.

## 3. Course Starter Simulation Files (Unlicensed Upstream Templates)

The base simulation environments and assets in `envs/` (`envs/marrtino_arm.py`, `envs/assets/marrtino.xml`, `envs/assets/reacher3.xml`, the `v6` adaptations of `reacher_v6.py` and `reacher3_v6.py`) and the original `run.py` scaffold originate from the Sapienza University of Rome Machine Learning course starter materials (Prof. Luca Iocchi). Because the upstream starter files did not include an open-source license, they are not relicensed under the MIT License and remain subject to their original author's copyright.

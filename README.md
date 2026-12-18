# Bridge crack detection and GSD: COMP11131 Group Project

How image resolution (ground sampling distance, GSD) affects crack detection in drone imagery,
tested on bridge concrete and linked to Sentinel-1 InSAR (EGMS) bridge displacement.

## Repository
This is the group's working repository: https://github.com/reliablejoseph30/bridge-crack-gsd
The submitted archive (COMP11131_A2_Group_Code_Archive.zip) is a snapshot of it at submission (December 2026).

## Repository
This is the group's working repository: https://github.com/reliablejoseph30/bridge-crack-gsd
The submitted archive (COMP11131_A2_Group_Code_Archive.zip) is a snapshot of it at submission (December 2026).

## Folder layout
| Folder | Contents |
|---|---|
| `notebooks/` | Colab notebooks, numbered by stage (00_setup, 01_data, ...) |
| `scripts/` | Reusable Python functions |
| `figures/` | Final exported figures for the report and slides |
| `report/` | Report text drafts and tables |
| `data/` | Not in Git: datasets and checkpoints live on Google Drive (`bridge_crack_data/`) |

## Getting started
1. Add the shared Drive folder `bridge_crack_data` to your own Drive (Organize > Add shortcut > My Drive).
2. Open `notebooks/00_setup_template.ipynb` in Colab and choose Runtime > Change runtime type > T4 GPU.
3. Run all cells: the GPU line should say `True | Tesla T4`.
4. Start every new notebook with the same four setup cells.

## Environment (tested 24 Nov 2026, Google Colab, Tesla T4)
Installed by us: `segmentation-models-pytorch==0.6.0`
Colab built-in versions used: torch 2.14.1+cu130, opencv 4.14.0, scikit-image 0.25.2,
numpy 2.4.6, pandas 2.2.3, matplotlib 3.10.0

## Team
Toba (data and GSD), Yassin (baseline and evaluation), Gideon (U-Net and bridge test),
Ebenezer (satellite context), Oli (literature, references and presentation)

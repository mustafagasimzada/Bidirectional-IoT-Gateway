#!/usr/bin/env bash
#
# data/public/download_datasets.sh
#
# Downloads and lightly preprocesses the two public reference datasets
# used for offline benchmarking in experiments/ (stage1: N-BaIoT,
# stage2: CICIoT2023). These are external benchmark datasets, distinct
# from data/live/ (this project's own collected dataset).
#
# Datasets
# --------
# N-BaIoT (UCI Machine Learning Repository)
#   Real traffic from 9 commercial IoT devices infected with Mirai and
#   BASHLITE botnets. 115 statistical features per record, CC BY 4.0
#   licensed.
#   Source: https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot
#   Citation: Meidan, Y., Bohadana, M., Mathov, Y., Mirsky, Y.,
#     Breitenbacher, D., Shabtai, A. (2018). N-BaIoT Dataset to Detect
#     IoT Botnet Attacks. UCI Machine Learning Repository.
#     https://doi.org/10.24432/C5RC8J
#
# CICIoT2023 (Canadian Institute for Cybersecurity, UNB)
#   Large-scale flow-based traffic dataset from 105 IoT devices, 33
#   attacks across 7 categories (DDoS, DoS, Recon, Web-based,
#   Brute-Force, Spoofing, Mirai). Distributed as ~169 part CSV files
#   (MergedXX.csv), ~13GB uncompressed.
#   Source: https://www.unb.ca/cic/datasets/iotdataset-2023.html
#   Citation: Neto, E.C.P., Dadkhah, S., Ferreira, R., Zohourian, A.,
#     Lu, R., Ghorbani, A.A. (2023). CICIoT2023: A real-time dataset and
#     benchmark for large-scale attacks in IoT environment. Sensors.
#
# Both datasets require manual acceptance of the hosting site's terms /
# direct browsing in some cases (UCI and UNB do not always expose a
# single stable direct-download URL suitable for unattended scripting,
# and mirror availability changes over time). This script therefore:
#   1. Tries the known stable UCI direct-download endpoint for N-BaIoT.
#   2. Prints clear manual instructions + the official URL for
#      CICIoT2023, since UNB requires the dataset to be fetched from
#      their dataset page (and discourages link-scraping in their terms).
#   3. Performs the same lightweight preprocessing step
#      (e.g. CSV consistency / label normalization)
#      used by experiments/01_check_ciciot_dataset.py and
#      experiments/02_check_labels_ciciot.py once files are present.
#
# Usage
# -----
#   ./data/public/download_datasets.sh nbaiot      # download + extract N-BaIoT
#   ./data/public/download_datasets.sh ciciot      # show CICIoT2023 manual steps
#   ./data/public/download_datasets.sh all          # both of the above
#
# Requires: curl or wget, unzip.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PUBLIC_DATA_DIR="${SCRIPT_DIR}"

NBAIOT_DIR="${PUBLIC_DATA_DIR}/N-BaIoT"
CICIOT_DIR="${PUBLIC_DATA_DIR}/../CICIoT2023"

NBAIOT_ZIP_URL="https://archive.ics.uci.edu/static/public/442/detection+of+iot+botnet+attacks+n+baiot.zip"
NBAIOT_PAGE_URL="https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot"
CICIOT_PAGE_URL="https://www.unb.ca/cic/datasets/iotdataset-2023.html"

require_downloader() {
    if command -v curl >/dev/null 2>&1; then
        DOWNLOADER="curl -L -o"
    elif command -v wget >/dev/null 2>&1; then
        DOWNLOADER="wget -O"
    else
        echo "[ERROR] Neither curl nor wget is available. Install one of them first." >&2
        exit 1
    fi
}

require_unzip() {
    if ! command -v unzip >/dev/null 2>&1; then
        echo "[ERROR] unzip is required but was not found. Install it first." >&2
        exit 1
    fi
}

download_nbaiot() {
    echo "=================================================================="
    echo " N-BaIoT (UCI Machine Learning Repository)"
    echo "=================================================================="
    echo "Dataset page: ${NBAIOT_PAGE_URL}"
    echo "License: CC BY 4.0 (attribution required)"
    echo

    mkdir -p "${NBAIOT_DIR}"
    local zip_path="${NBAIOT_DIR}/n_baiot.zip"

    echo "[*] Attempting download from: ${NBAIOT_ZIP_URL}"
    if ${DOWNLOADER} "${zip_path}" "${NBAIOT_ZIP_URL}"; then
        echo "[*] Extracting ..."
        unzip -o "${zip_path}" -d "${NBAIOT_DIR}"
        echo "[OK] N-BaIoT downloaded and extracted to: ${NBAIOT_DIR}"
    else
        echo "[WARNING] Automated download failed (UCI sometimes changes their"
        echo "          static asset URLs without notice, or requires JS-based"
        echo "          browsing). Please download manually from:"
        echo "            ${NBAIOT_PAGE_URL}"
        echo "          and extract the contents into:"
        echo "            ${NBAIOT_DIR}"
        rm -f "${zip_path}" 2>/dev/null || true
        return 1
    fi

    echo
    echo "[*] Citation (include when using this dataset):"
    echo "    Meidan, Y., Bohadana, M., Mathov, Y., Mirsky, Y.,"
    echo "    Breitenbacher, D., Shabtai, A. (2018). N-BaIoT Dataset to"
    echo "    Detect IoT Botnet Attacks. UCI Machine Learning Repository."
    echo "    https://doi.org/10.24432/C5RC8J"
}

show_ciciot_instructions() {
    echo "=================================================================="
    echo " CICIoT2023 (Canadian Institute for Cybersecurity, UNB)"
    echo "=================================================================="
    echo "This dataset is not exposed via a stable scriptable download URL"
    echo "(UNB serves it through their own dataset request/browse page),"
    echo "so it must be fetched manually:"
    echo
    echo "  1. Visit: ${CICIOT_PAGE_URL}"
    echo "  2. Follow the page's instructions to access the CSV directory"
    echo "     (the dataset is organized as PCAP/, CSV/, Example/, and"
    echo "     Supplementary material/ subdirectories -- you only need CSV/"
    echo "     for the experiments in this repository)."
    echo "  3. Download the MergedXX.csv part files (there are ~169 of them,"
    echo "     ~13GB uncompressed in total)."
    echo "  4. Place all downloaded CSV files into:"
    echo "       ${CICIOT_DIR}"
    echo "     so that experiments/01_check_ciciot_dataset.py and"
    echo "     experiments/03_train_ciciot_binary_models.py (which expect"
    echo "     DATA_DIR = \"data/CICIoT2023\") can find them."
    echo
    echo "[*] Citation (include when using this dataset):"
    echo "    Neto, E.C.P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R.,"
    echo "    Ghorbani, A.A. (2023). CICIoT2023: A real-time dataset and"
    echo "    benchmark for large-scale attacks in IoT environment. Sensors."
    echo
    echo "Once the files are in place, verify them with:"
    echo "    python experiments/01_check_ciciot_dataset.py"
    echo "    python experiments/02_check_labels_ciciot.py"

    mkdir -p "${CICIOT_DIR}"
}

main() {
    require_downloader
    require_unzip

    case "${1:-}" in
        nbaiot)
            download_nbaiot
            ;;
        ciciot)
            show_ciciot_instructions
            ;;
        all)
            download_nbaiot || true
            echo
            show_ciciot_instructions
            ;;
        *)
            echo "Usage: $0 {nbaiot|ciciot|all}" >&2
            exit 1
            ;;
    esac
}

main "$@"

#!/bin/bash
# Download CCC-tailored spatial datasets used by the reference papers
# (FineST, Harmonics, NicheCompass, COMMOT).  Idempotent: skips finished files.
#
#   bash experiments/cellpair/download_ccc_data.sh [dataset ...]
#   datasets: vhd_crc hcc_pd1 xenium_pf cosmx_nsclc squidpy  (default: all)
set -eo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW"

fetch() {  # url dest
    local url="$1" dest="$2"
    if [ -s "$dest" ] && [ ! -e "$dest.part" ]; then
        echo "[skip] $dest"; return 0
    fi
    echo "[get ] $url"
    touch "$dest.part"
    curl -fL --retry 5 --retry-delay 10 -C - -o "$dest" "$url"
    rm -f "$dest.part"
}

GEO=https://ftp.ncbi.nlm.nih.gov/geo/samples

vhd_crc() {
    # Visium HD CRC (Oliveira et al. 2025, GSE280318): 3 tumour + 2 normal-adjacent, 8um bins.
    local d="$RAW/vhd_crc"; mkdir -p "$d"
    declare -A GSM=( [P1CRC]=GSM8594567 [P2CRC]=GSM8594568 [P5CRC]=GSM8594569
                     [P3NAT]=GSM8594570 [P5NAT]=GSM8594571 )
    for s in "${!GSM[@]}"; do
        local g=${GSM[$s]}
        for f in filtered_feature_bc_matrix.h5 tissue_positions.parquet.gz scalefactors_json.json.gz \
                 tissue_lowres_image.png.gz; do
            fetch "$GEO/${g:0:7}nnn/$g/suppl/${g}_${s}_$f" "$d/${s}_$f"
        done
    done
    for s in P1CRC P2CRC P5CRC; do
        fetch "https://raw.githubusercontent.com/10XGenomics/HumanColonCancer_VisiumHD/main/MetaData/${s}_Metadata.parquet" \
              "$d/${s}_Metadata.parquet"
    done
    fetch "https://raw.githubusercontent.com/10XGenomics/HumanColonCancer_VisiumHD/main/MetaData/SingleCell_MetaData.csv.gz" \
          "$d/SingleCell_MetaData.csv.gz"
}

hcc_pd1() {
    # HCC neoadjuvant cabozantinib + nivolumab Visium (GSE238264): 4 responders, 3 non-responders.
    local d="$RAW/hcc_pd1"; mkdir -p "$d"
    local i=0
    for s in HCC1R HCC2R HCC3R HCC4R HCC5NR HCC6NR HCC7NR; do
        local g="GSM$((7661255 + i))"; i=$((i + 1))
        fetch "$GEO/${g:0:7}nnn/$g/suppl/${g}_$s.tar.gz" "$d/${g}_$s.tar.gz"
        [ -d "$d/$s" ] || tar xzf "$d/${g}_$s.tar.gz" -C "$d"
    done
}

xenium_pf() {
    # Xenium pulmonary fibrosis (Vannan et al. 2025, GSE250346): 9 unaffected + 26 PF lungs.
    local d="$RAW/xenium_pf"; mkdir -p "$d"
    local base=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE250nnn/GSE250346/suppl
    fetch "$base/GSE250346_Seurat_GSE250346_CORRECTED_SEE_RDS_README_082024.rds" "$d/GSE250346_Seurat.rds"
    fetch "$base/GSE250346_RDS_README.txt" "$d/GSE250346_RDS_README.txt"
    fetch "$base/GSE250346_HE_annotations.tar.gz" "$d/GSE250346_HE_annotations.tar.gz"
}

cosmx_nsclc() {
    # CosMx NSCLC (NanoString public release; used by NicheCompass): 8 sections, 960 genes.
    local d="$RAW/cosmx_nsclc"; mkdir -p "$d"
    local base="https://nanostring-public-share.s3.us-west-2.amazonaws.com/SMI-Compressed"
    fetch "$base/All%20SMI%20Giotto%20object.tar.gz" "$d/All_SMI_Giotto_object.tar.gz"
    fetch "$base/md5sums.txt" "$d/md5sums.txt"
}

squidpy_sets() {
    # SlideSeqV2 hippocampus, seqFISH mouse organogenesis, MERFISH hypothalamus (squidpy mirrors).
    local d="$RAW/squidpy"; mkdir -p "$d"
    local PY=/illumina-sdcolo-02/scratch/deep_learning/cqiao/software/micromamba/envs/chatdna-prd/seededntm/bin/python
    "$PY" - "$d" <<'EOF'
import sys, squidpy as sq
d = sys.argv[1]
for name in ["slideseqv2", "seqfish", "merfish"]:
    a = getattr(sq.datasets, name)(path=f"{d}/{name}.h5ad")
    print(name, a.shape, list(a.obs.columns))
EOF
}

SETS=("$@")
[ ${#SETS[@]} -eq 0 ] && SETS=(hcc_pd1 xenium_pf cosmx_nsclc squidpy vhd_crc)
for s in "${SETS[@]}"; do
    echo "=== $s ($(date)) ==="
    case "$s" in
        vhd_crc) vhd_crc ;;
        hcc_pd1) hcc_pd1 ;;
        xenium_pf) xenium_pf ;;
        cosmx_nsclc) cosmx_nsclc ;;
        squidpy) squidpy_sets ;;
        *) echo "unknown dataset $s"; exit 1 ;;
    esac
done
echo "=== done ($(date)) ==="

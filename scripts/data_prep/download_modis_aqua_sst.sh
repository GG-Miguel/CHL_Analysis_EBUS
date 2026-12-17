#!/bin/bash
# Download MODIS-Aqua L3m 8-day 4 km SST (R2019.0) from NASA OB.DAAC.
#
#   bash scripts/data_prep/download_modis_aqua_sst.sh [nsst|sst] [DEST_DIR]
#
#   nsst  night-time 11 µm SST (default; no diurnal warming)   1108 files, ~23 GB
#   sst   day-time 11 µm SST                                    1112 files, ~25 GB
#   DEST_DIR default: /data/mgg/Satelite/SST/MODIS_AQUA
#
# URL lists were built from the public NASA CMR catalogue (short names
# MODISA_L3m_NSST / MODISA_L3m_SST, granules AQUA_MODIS.*.L3m.8D.*.sst.4km.nc)
# and are stored next to this script. Downloading needs an Earthdata login:
# put this line in ~/.netrc (chmod 600 ~/.netrc)
#     machine urs.earthdata.nasa.gov login <USER> password <PASSWORD>
# or the script asks for the credentials and keeps them only in a temporary file.
# Files already present (non-empty) are skipped, so the script can be re-run to resume.
set -euo pipefail

PROD="${1:-nsst}"
DEST="${2:-/data/mgg/Satelite/SST/MODIS_AQUA}"
HERE="$(cd "$(dirname "$0")" && pwd)"
LIST="$HERE/modis_aqua_l3m_8d_${PROD}_4km_urls.txt"
[ -f "$LIST" ] || { echo "No URL list $LIST (use nsst or sst)"; exit 1; }
mkdir -p "$DEST"

cookiejar=$(mktemp)
tmpnetrc=$(mktemp)
chmod 600 "$cookiejar" "$tmpnetrc"
trap 'rm -f "$cookiejar" "$tmpnetrc"' EXIT
if grep -qs "machine urs.earthdata.nasa.gov" ~/.netrc; then
    NETRC="$HOME/.netrc"
else
    read -r -p "Earthdata username: " user
    read -r -s -p "Earthdata password: " pass; echo
    printf 'machine urs.earthdata.nasa.gov login %s password %s\n' "$user" "$pass" > "$tmpnetrc"
    NETRC="$tmpnetrc"
fi

n_total=$(grep -c . "$LIST")
n=0; n_new=0; n_skip=0; n_fail=0
while read -r url; do
    [ -z "$url" ] && continue
    n=$((n + 1))
    f="$DEST/${url##*/}"
    if [ -s "$f" ]; then n_skip=$((n_skip + 1)); continue; fi
    if curl -fsSL --retry 3 --retry-delay 5 --netrc-file "$NETRC" -b "$cookiejar" -c "$cookiejar" \
            -o "$f.part" "$url"; then
        mv "$f.part" "$f"; n_new=$((n_new + 1))
    else
        rm -f "$f.part"; n_fail=$((n_fail + 1)); echo "FAILED: $url"
    fi
    if [ $((n % 25)) -eq 0 ]; then echo "$n/$n_total (new $n_new, skipped $n_skip, failed $n_fail)"; fi
done < "$LIST"
echo "Done: $n_total listed, $n_new downloaded, $n_skip already present, $n_fail failed -> $DEST"

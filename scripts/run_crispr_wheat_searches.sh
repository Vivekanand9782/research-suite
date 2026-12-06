#!/usr/bin/env bash
# Discover and download literature for the CRISPR-wheat BNF document.
#
# Execution model:
#   1. Run up to six scrape-hybrid --rank-only jobs concurrently.
#   2. Balance each concurrent job with a distinct starting key and full-pool fallback.
#   3. After all discovery jobs finish, download PDFs serially by theme. Each
#      downloader still uses DOWNLOAD_WORKERS internally, but separate downloader
#      processes never race in the shared PDF directory.
#   4. Never invoke ASTA or Feynman synthesis; PDF downloads ingest into
#      Research Wiki unless DOWNLOAD_ONLY=1.
#
# Run from any directory:
#   bash /Users/vivekanandsirohi/Desktop/antigravity/paper_agent/scripts/run_crispr_wheat_searches.sh
#
# Useful overrides:
#   ONLY=02_wheat_apigenin_crispr bash .../run_crispr_wheat_searches.sh
#   FORCE=1 ONLY=02_wheat_apigenin_crispr bash .../run_crispr_wheat_searches.sh
#   STAGE2_NUM_RELATED=50 bash .../run_crispr_wheat_searches.sh
#   KEY_CONCURRENCY=3 bash .../run_crispr_wheat_searches.sh
#   WORKERS_PER_PIPELINE=1 bash .../run_crispr_wheat_searches.sh
#   PDF_DIR=/path/to/pdfs bash .../run_crispr_wheat_searches.sh
#   DOWNLOAD_ONLY=1 bash .../run_crispr_wheat_searches.sh

# Do not enable `set -u`: macOS Bash 3.2 treats declared-but-empty indexed
# arrays as unbound, which breaks the bounded worker-pool bookkeeping.
set -o pipefail

ROOT="${ANTIGRAVITY_ROOT:-/Users/vivekanandsirohi/Desktop/antigravity}"
PAPER_AGENT_ROOT="$ROOT"
if [[ -f "$ROOT/paper-downloader/src/main.py" ]]; then
  PAPER_AGENT_ROOT="$ROOT/paper-downloader"
elif [[ -f "$ROOT/paper_agent/src/main.py" ]]; then
  PAPER_AGENT_ROOT="$ROOT/paper_agent"
fi
MAIN="$PAPER_AGENT_ROOT/src/main.py"
DNS_GUARD="$PAPER_AGENT_ROOT/scripts/check_provider_dns.py"
PYTHON_BIN="${PAPER_AGENT_PYTHON:-$ROOT/.venv/bin/python3}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3 2>/dev/null || true)"
fi
OUT_ROOT="${OUT_ROOT:-$PAPER_AGENT_ROOT/pipeline_output/crispr_wheat}"
PDF_DIR="${PDF_DIR:-$ROOT/data}"
LOCK_DIR="${LOCK_DIR:-$PAPER_AGENT_ROOT/pipeline_output/.six_key_discovery.lock}"
ONLY="${ONLY:-}"
FORCE="${FORCE:-0}"
ALLOW_CONCURRENT="${ALLOW_CONCURRENT:-0}"
KEY_CONCURRENCY="${KEY_CONCURRENCY:-6}"
WORKERS_PER_PIPELINE="${WORKERS_PER_PIPELINE:-${WORKERS:-1}}"
DISCOVERY_ATTEMPTS="${DISCOVERY_ATTEMPTS:-2}"
TITLE_BATCH_SIZE="${TITLE_BATCH_SIZE:-50}"
DOWNLOAD_WORKERS="${DOWNLOAD_WORKERS:-4}"
STAGE1_THRESHOLD="${STAGE1_THRESHOLD:-75}"
STAGE2_NUM_RELATED="${STAGE2_NUM_RELATED:-30}"
FINAL_THRESHOLD="${FINAL_THRESHOLD:-70}"
DOWNLOAD_ONLY="${DOWNLOAD_ONLY:-0}"
DNS_READINESS_ENABLED="${DNS_READINESS_ENABLED:-1}"
DNS_READINESS_ATTEMPTS="${DNS_READINESS_ATTEMPTS:-18}"
DNS_READINESS_DELAY_SECONDS="${DNS_READINESS_DELAY_SECONDS:-10}"
DNS_FAILURE_THRESHOLD="${DNS_FAILURE_THRESHOLD:-10}"
DNS_ERROR_PATTERN='nodename nor servname provided|name or service not known|temporary failure in name resolution|getaddrinfo failed|failed to resolve'
DOWNLOAD_ONLY_ARGS=()
if [[ "$DOWNLOAD_ONLY" == "1" ]]; then
  DOWNLOAD_ONLY_ARGS+=(--download-only)
elif [[ "$DOWNLOAD_ONLY" != "0" ]]; then
  printf 'DOWNLOAD_ONLY must be 0 or 1 (received %s).\n' "$DOWNLOAD_ONLY" >&2
  exit 2
fi

if [[ ! -f "$MAIN" ]]; then
  printf 'Paper Agent entry point not found: %s\n' "$MAIN" >&2
  exit 2
fi
if [[ ! -f "$DNS_GUARD" ]]; then
  printf 'Provider DNS guard not found: %s\n' "$DNS_GUARD" >&2
  exit 2
fi
if [[ -z "$PYTHON_BIN" || ! -x "$PYTHON_BIN" ]]; then
  printf 'Paper Agent Python interpreter not found: %s\n' "$PYTHON_BIN" >&2
  exit 2
fi

for numeric_setting in KEY_CONCURRENCY WORKERS_PER_PIPELINE DISCOVERY_ATTEMPTS TITLE_BATCH_SIZE DOWNLOAD_WORKERS DNS_READINESS_ATTEMPTS DNS_FAILURE_THRESHOLD; do
  numeric_value="${!numeric_setting}"
  if [[ ! "$numeric_value" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s must be a positive integer (received %s).\n' \
      "$numeric_setting" "$numeric_value" >&2
    exit 2
  fi
done

if [[ ! "$DNS_READINESS_DELAY_SECONDS" =~ ^[0-9]+$ ]]; then
  printf 'DNS_READINESS_DELAY_SECONDS must be a non-negative integer (received %s).\n' \
    "$DNS_READINESS_DELAY_SECONDS" >&2
  exit 2
fi

wait_for_provider_dns() {
  if [[ "$DNS_READINESS_ENABLED" == "0" ]]; then
    return 0
  fi
  "$PYTHON_BIN" "$DNS_GUARD" \
    --attempts "$DNS_READINESS_ATTEMPTS" \
    --delay-seconds "$DNS_READINESS_DELAY_SECONDS"
}

# Prevent overlapping Paper Agent batches from sharing the same key pool and
# writing into the same outputs. The lock is recovered only when its owner PID
# no longer exists. ALLOW_CONCURRENT bypasses the process scan, not the lock.
if [[ "$ALLOW_CONCURRENT" != "1" ]] && \
   ps -axo command= | grep -q '[p]ython3 .*src/main.py scrape-hybrid'; then
  printf '%s\n' 'Another Paper Agent scrape-hybrid process is active.' >&2
  printf '%s\n' 'Wait for it to finish before starting this batch.' >&2
  exit 3
fi

acquire_batch_lock() {
  local owner_pid=""
  local guard_dir="${LOCK_DIR}.acquire"
  local status=0
  mkdir -p "$(dirname "$LOCK_DIR")"
  if ! mkdir "$guard_dir" 2>/dev/null; then
    printf 'Batch-lock acquisition is already in progress; refusing unsafe recovery: %s\n' \
      "$guard_dir" >&2
    return 3
  fi

  if mkdir "$LOCK_DIR" 2>/dev/null; then
    if ! printf '%s\n' "$$" > "$LOCK_DIR/pid"; then
      rm -rf "$LOCK_DIR"
      status=3
    fi
  else
    [[ -f "$LOCK_DIR/pid" ]] && owner_pid="$(cat "$LOCK_DIR/pid" 2>/dev/null)"
    if [[ ! "$owner_pid" =~ ^[1-9][0-9]*$ ]]; then
      printf 'Batch lock has no valid owner PID; refusing unsafe recovery: %s\n' \
        "$LOCK_DIR" >&2
      status=3
    elif kill -0 "$owner_pid" 2>/dev/null; then
      printf 'Another six-key batch (PID %s) owns the lock: %s\n' \
        "$owner_pid" "$LOCK_DIR" >&2
      status=3
    else
      printf 'Recovering stale batch lock: %s\n' "$LOCK_DIR" >&2
      rm -rf "$LOCK_DIR"
      if ! mkdir "$LOCK_DIR" 2>/dev/null || \
         ! printf '%s\n' "$$" > "$LOCK_DIR/pid"; then
        printf 'Could not acquire batch lock: %s\n' "$LOCK_DIR" >&2
        rm -rf "$LOCK_DIR"
        status=3
      fi
    fi
  fi

  if ! rmdir "$guard_dir" 2>/dev/null; then
    printf 'Could not release batch-lock acquisition guard: %s\n' \
      "$guard_dir" >&2
    if (( status == 0 )); then
      rm -rf "$LOCK_DIR"
    fi
    status=3
  fi
  return "$status"
}

release_lock() {
  local owner_pid=""
  [[ -f "$LOCK_DIR/pid" ]] && owner_pid="$(cat "$LOCK_DIR/pid" 2>/dev/null)"
  if [[ "$owner_pid" == "$$" ]]; then
    rm -rf "$LOCK_DIR"
  fi
}

acquire_batch_lock || exit $?
trap release_lock EXIT

if ! wait_for_provider_dns; then
  printf 'Provider DNS readiness failed; no production jobs were launched.\n' >&2
  exit 75
fi

# Prefer keys already exported by the caller. Otherwise read the same .env files
# as Paper Agent (paper_agent/.env first, then the workspace .env). The key
# values are captured silently and are never printed or written to run logs.
KEYS_RAW="${GENERAL_COMPUTE_API_KEYS:-${GENERAL_COMPUTE_API_KEY:-}}"
if [[ -z "$KEYS_RAW" ]]; then
  KEYS_RAW="$("$PYTHON_BIN" - "$ROOT" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
paper_agent_root = root
if (root / "paper-downloader" / ".env").exists():
    paper_agent_root = root / "paper-downloader"
elif (root / "paper_agent" / ".env").exists():
    paper_agent_root = root / "paper_agent"
for path in (paper_agent_root / ".env", root / ".env"):
    if not path.exists():
        continue
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() == "GENERAL_COMPUTE_API_KEYS":
            print(value.strip().strip("\"'"), end="")
            raise SystemExit(0)
raise SystemExit(0)
PY
)"
fi

IFS=', ' read -r -a KEY_CANDIDATES <<< "$KEYS_RAW"
GC_KEYS=()
for candidate in "${KEY_CANDIDATES[@]}"; do
  [[ -n "$candidate" ]] || continue
  duplicate=0
  for existing in "${GC_KEYS[@]}"; do
    if [[ "$candidate" == "$existing" ]]; then
      duplicate=1
      break
    fi
  done
  if [[ "$duplicate" == "0" ]]; then
    GC_KEYS+=("$candidate")
  fi
done
unset KEYS_RAW KEY_CANDIDATES candidate existing

if (( ${#GC_KEYS[@]} < KEY_CONCURRENCY )); then
  printf 'Need %d distinct General Compute keys, but only %d were found.\n' \
    "$KEY_CONCURRENCY" "${#GC_KEYS[@]}" >&2
  printf 'Set GENERAL_COMPUTE_API_KEYS to a comma-separated key list.\n' >&2
  exit 2
fi

GC_KEY_POOL="$(IFS=,; printf '%s' "${GC_KEYS[*]}")"
printf 'Parallel discovery: %d pipelines, balanced key offsets with full-pool fallback, %d worker each.\n' \
  "$KEY_CONCURRENCY" "$WORKERS_PER_PIPELINE"
printf 'Configured General Compute keys found: %d (values hidden).\n' "${#GC_KEYS[@]}"

# Each entry is slug|research prompt. The prompts are intentionally scoped to
# minimize overlap while covering the scientific and translational literature.
QUERIES=(
  "01_landscape|Engineering biological nitrogen fixation in wheat and other cereal crops: comparative reviews, evidence, and research roadmaps for associative diazotrophs, engineered root-nodule symbiosis, and organelle-targeted nif expression, from foundational work through 2026"
  "02_wheat_apigenin_crispr|CRISPR-Cas multiplex editing of CYP75B flavone hydroxylase homoeologs in hexaploid wheat and rice to increase apigenin root exudation, diazotroph biofilms, biological nitrogen fixation, nitrogen uptake, and grain yield under low nitrogen, including Yan 2022 and Tajima 2025"
  "03_root_exudates_biofilms|Engineering cereal root exudates to recruit nitrogen-fixing bacteria: apigenin, flavones, isoflavones, sugars, amino acids and organic acids controlling chemotaxis, exopolysaccharide production, biofilm formation, rhizoplane colonization, and nitrogen transfer to plants"
  "04_mucilage_benzoic_acid|Mucilage-associated nitrogen fixation in maize, sugarcane, and cereals: aerial and nodal root architecture, border cells, mucilage composition and hypoxia, benzoic-acid recruitment of Paraburkholderia, trait genetics, breeding, and transferability to wheat"
  "05_cereal_diazotrophs_inoculants|Associative and endophytic nitrogen fixation in wheat and cereals by Azospirillum, Azotobacter, Herbaspirillum, Gluconacetobacter, Azoarcus, Azorhizobium, and Paraburkholderia: microbiome ecology, root colonization, inoculants, synthetic communities, nitrogen transfer, and yield"
  "06_plant_controlled_bacterial_circuits|Synthetic biology for plant-controlled associative nitrogen fixation: rhizopine scyllo-inosamine and root-exudate-inducible bacterial circuits, engineered nifA-NifL regulation, ammonium-resistant nitrogenase, partner specificity, biosensors, containment, and nitrogen delivery to cereals"
  "07_organelle_nitrogenase_evidence|Engineering autonomous nitrogen fixation in eukaryotes and cereals by mitochondrial or chloroplast nif expression: functional NifH, NifB, and NifDK evidence in yeast, tobacco, rice, and other plants, complete-pathway reconstitution attempts, and remaining barriers"
  "08_minimal_nif_and_cofactors|Minimal and compact nitrogenase gene systems for plant engineering: refactored Klebsiella nif clusters, thermophilic NifEN-independent nifHBDK systems, NifB-co and FeMo-co biosynthesis, and NifU, NifS, NifEN, NifV, NifQ accessory requirements"
  "09_mitochondrial_import_expression|Plant mitochondrial targeting of multiple nitrogenase proteins: targeting-peptide selection, mitochondrial processing peptidase cleavage, degradation-resistant NifD variants, solubility, import, polyprotein designs, stoichiometry, transgene silencing, and stable cereal expression"
  "10_nitrogenase_oxygen_energy_electrons|Physiological requirements for active nitrogenase in plant organelles: oxygen protection, respiratory microaerobiosis, ATP demand, electron donors including ferredoxin and flavodoxin, iron-sulfur cluster assembly, molybdenum supply, and homocitrate supply"
  "11_nod_factor_common_symbiosis|Engineering Nod-factor perception and the common symbiosis pathway in rice, barley, wheat, and other cereals: LysM NFR1-NFR5, CERK1-MYR1 and chimeric receptors, SYMRK, POLLUX, CASTOR, nucleoporins, CCaMK, CYCLOPS, and calcium spiking"
  "12_rhizobial_nod_activation|Engineering cereal-rhizobium communication upstream of nodulation: flavonoid and isoflavonoid biosynthesis, secretion and transport, NodD ligand specificity and dose, flavonoid-independent or synthetic NodD switches, nodABC activation, and lipochitooligosaccharide production"
  "13_nodule_organogenesis|Reconstructing nitrogen-fixing nodule organogenesis in non-legume cereals: NIN and NIN-like proteins, cytokinin CRE1-LHK1, auxin, NF-YA and NF-YB, LBD16, SHR-SCR, NOOT, cortical cell identity, and CLE-CEP autoregulation"
  "14_infection_symbiosome|Engineering rhizobial infection and symbiosome development in cereals: root-hair curling, infection threads, RPG, NPL, SCARN, CBS1, EPR3, SYMREM1-FLOT4 infectosome nanodomains, bacterial release, NCR peptides, and host-range barriers"
  "15_nodule_oxygen_metabolic_exchange|Engineering a nitrogen-fixing microenvironment and nutrient exchange in synthetic cereal nodules: leghemoglobin and nonsymbiotic plant hemoglobins, oxygen diffusion and buffering, heme biosynthesis, carbon and dicarboxylate supply, ammonium and amino-acid transport, and symbiosome maturation"
  "16_hexaploid_wheat_engineering|Enabling technologies for multigene biological nitrogen fixation engineering in hexaploid wheat: multiplex and polycistronic CRISPR, homoeolog targeting, transformation and regeneration, transgene stacking, tissue-specific promoters, off-target analysis, and stable heritable expression"
  "17_bnf_validation_methods|Rigorous measurement of biological nitrogen fixation and nitrogen transfer in cereal-diazotroph systems: 15N2 incorporation by IRMS, 15N isotope dilution and natural abundance, acetylene reduction, nifH qPCR and metagenomics, ammonia flux, whole-plant nitrogen balance, controls, contamination, and false positives"
  "18_field_robustness|Field validation of engineered associative nitrogen fixation in wheat and cereals: genotype-by-environment effects, soil nitrogen and oxygen, microbiome persistence, inoculant formulation and seed coating, multi-location trials, fertilizer replacement, grain yield, grain quality, and nitrogen-use efficiency"
  "19_biosafety_regulation|Ecological biosafety and regulation of CRISPR wheat and engineered diazotrophs for biological nitrogen fixation: horizontal gene transfer, microbial escape and persistence, non-target microbiome effects, crop gene flow, genetic containment, resistance evolution, food safety, and regulatory frameworks"
  "20_nitrogen_impact_assessment|Nitrogen fertilizer dependence of wheat: global and Indian nitrogen budgets, nitrogen-use efficiency, urea economics and subsidies, nitrous oxide and ammonia emissions, nitrate leaching and eutrophication, and life-cycle and techno-economic assessment of biological nitrogen fixation"
)

SELECTED_QUERY_COUNT=0
for entry in "${QUERIES[@]}"; do
  slug="${entry%%|*}"
  if [[ -z "$ONLY" || "$slug" == "$ONLY" ]]; then
    SELECTED_QUERY_COUNT=$((SELECTED_QUERY_COUNT + 1))
  fi
done
if (( SELECTED_QUERY_COUNT == 0 )); then
  printf 'No curated CRISPR theme matches ONLY=%s.\n' "${ONLY:-<empty>}" >&2
  exit 2
fi

DISCOVERY_ARGS=(
  --stage1-threshold "$STAGE1_THRESHOLD"
  --stage2-num-related "$STAGE2_NUM_RELATED"
  --final-threshold "$FINAL_THRESHOLD"
  --workers "$WORKERS_PER_PIPELINE"
  --secondary-abstract-ranking
  --rank-only
  --yes
)

mkdir -p "$OUT_ROOT" "$PDF_DIR"
failures=()
DISCOVERY_PIDS=()
DISCOVERY_SLUGS=()
DISCOVERY_LOGS=()
ACTIVE_DOWNLOAD_PID=""

run_discovery() {
  local slug="$1"
  local query="$2"
  local key_offset="$3"
  local output_dir="$OUT_ROOT/$slug"
  local final_list="$output_dir/hybrid_final_to_download.md"
  local child_pid=""
  local status=1
  local attempt attempt_log_start dns_failure_count degraded_list

  # Every process receives the complete fallback pool, but starts at a distinct
  # offset. HTTP 401/403 and transient failures can therefore rotate to another
  # key instead of aborting the whole ranking batch.
  export GENERAL_COMPUTE_API_KEYS="$GC_KEY_POOL"
  unset GENERAL_COMPUTE_API_KEY
  export GENERAL_COMPUTE_TIMEOUT="${GENERAL_COMPUTE_TIMEOUT:-180}"
  export GENERAL_COMPUTE_MAX_RETRIES="${GENERAL_COMPUTE_MAX_RETRIES:-6}"
  export PAPER_AGENT_TITLE_BATCH_SIZE="$TITLE_BATCH_SIZE"
  export HYBRID_NETWORK_WORKERS="${HYBRID_NETWORK_WORKERS:-4}"
  export HYBRID_RESUME_ENABLED="${HYBRID_RESUME_ENABLED:-true}"
  export HYBRID_MAX_GENERATED_QUERIES="${HYBRID_MAX_GENERATED_QUERIES:-12}"
  export HYBRID_STAGE1_SEED_LIMIT="${HYBRID_STAGE1_SEED_LIMIT:-50}"
  export HYBRID_STAGE2_PREFILTER_LIMIT="${HYBRID_STAGE2_PREFILTER_LIMIT:-600}"
  export HYBRID_SCHOLAR_PROVIDER="${HYBRID_SCHOLAR_PROVIDER:-openalex}"
  export SEMANTIC_SCHOLAR_ENABLED="${SEMANTIC_SCHOLAR_ENABLED:-false}"
  # HCN SEC pacing per pipeline: 6 pipelines share the same 4 Aerolink keys,
  # so each process budgets ~1/6 of the per-key TPM and ~3 in-flight requests
  # (6 x 3 = 18 concurrent total, the measured-safe ceiling).
  export GENERAL_COMPUTE_MAX_IN_FLIGHT="${GENERAL_COMPUTE_MAX_IN_FLIGHT:-3}"
  export GENERAL_COMPUTE_MAX_TPM_PER_KEY="${GENERAL_COMPUTE_MAX_TPM_PER_KEY:-53333}"
  export GENERAL_COMPUTE_MAX_REQ_PER_WINDOW="${GENERAL_COMPUTE_MAX_REQ_PER_WINDOW:-1500}"

  forward_discovery_signal() {
    local wait_step
    if [[ -n "$child_pid" ]] && kill -0 "$child_pid" 2>/dev/null; then
      kill -TERM "$child_pid" 2>/dev/null || true
      for wait_step in $(seq 1 20); do
        kill -0 "$child_pid" 2>/dev/null || break
        sleep 0.25
      done
      if kill -0 "$child_pid" 2>/dev/null; then
        kill -KILL "$child_pid" 2>/dev/null || true
      fi
      wait "$child_pid" 2>/dev/null || true
    fi
    exit 143
  }
  trap forward_discovery_signal INT TERM HUP

  for ((attempt = 1; attempt <= DISCOVERY_ATTEMPTS; attempt++)); do
    if ! wait_for_provider_dns; then
      status=75
      printf '[error] Provider DNS unavailable before discovery attempt %d: %s\n' \
        "$attempt" "$slug" >&2
      break
    fi
    attempt_log_start=1
    if [[ -f "$output_dir/discovery.log" ]]; then
      attempt_log_start="$(( $(wc -l < "$output_dir/discovery.log") + 1 ))"
    fi
    export GENERAL_COMPUTE_KEY_OFFSET="$(( (key_offset + attempt - 1) % ${#GC_KEYS[@]} ))"
    export OPENALEX_KEY_OFFSET="$GENERAL_COMPUTE_KEY_OFFSET"
    printf '[discovery attempt %d/%d, key offset %d] %s\n' \
      "$attempt" "$DISCOVERY_ATTEMPTS" "$GENERAL_COMPUTE_KEY_OFFSET" "$slug"

    PYTHONUNBUFFERED=1 "$PYTHON_BIN" -u "$MAIN" scrape-hybrid "$query" \
      --output-dir "$output_dir" \
      "${DISCOVERY_ARGS[@]}" &
    child_pid=$!
    wait "$child_pid"
    status=$?
    child_pid=""

    dns_failure_count=0
    if [[ -f "$output_dir/discovery.log" ]]; then
      dns_failure_count="$(
        tail -n +"$attempt_log_start" "$output_dir/discovery.log" 2>/dev/null \
          | grep -Eic "$DNS_ERROR_PATTERN" || true
      )"
    fi
    if (( dns_failure_count >= DNS_FAILURE_THRESHOLD )); then
      status=75
      printf '[warning] Systemic DNS failure detected (%d events, threshold %d): %s\n' \
        "$dns_failure_count" "$DNS_FAILURE_THRESHOLD" "$slug" >&2
      if [[ -s "$final_list" ]]; then
        degraded_list="$output_dir/hybrid_final_to_download.dns_degraded_attempt_${attempt}.md"
        mv -f "$final_list" "$degraded_list"
        printf '[warning] Quarantined degraded ranked list: %s\n' \
          "$degraded_list" >&2
      fi
    fi

    if (( status == 0 )) && [[ -s "$final_list" ]]; then
      touch "$output_dir/.discovery_complete"
      trap - INT TERM HUP
      return 0
    fi

    rm -f "$output_dir/.discovery_complete"
    if (( status == 0 )); then
      status=3
      printf '[error] Ranked list was not created: %s\n' "$final_list" >&2
    else
      printf '[warning] Discovery attempt %d failed with status %d: %s\n' \
        "$attempt" "$status" "$slug" >&2
    fi
    if (( attempt < DISCOVERY_ATTEMPTS )); then
      sleep "$((attempt * 5))"
    fi
  done

  trap - INT TERM HUP
  return "$status"
}

wait_for_discovery_batch() {
  local index pid slug log_path
  for ((index = 0; index < ${#DISCOVERY_PIDS[@]}; index++)); do
    pid="${DISCOVERY_PIDS[$index]}"
    slug="${DISCOVERY_SLUGS[$index]}"
    log_path="${DISCOVERY_LOGS[$index]}"
    if wait "$pid"; then
      printf '[discovery done] %s (log: %s)\n' "$slug" "$log_path"
    else
      failures+=("$slug:discovery")
      printf '[discovery failed] %s (log: %s)\n' "$slug" "$log_path" >&2
      tail -n 20 "$log_path" >&2 || true
    fi
  done
  DISCOVERY_PIDS=()
  DISCOVERY_SLUGS=()
  DISCOVERY_LOGS=()
}

stop_background_jobs() {
  local pid wait_step
  local active_pids=()
  trap - INT TERM HUP
  printf '
Stopping active Paper Agent jobs...
' >&2
  for pid in "${DISCOVERY_PIDS[@]}"; do
    active_pids+=("$pid")
  done
  if [[ -n "$ACTIVE_DOWNLOAD_PID" ]]; then
    active_pids+=("$ACTIVE_DOWNLOAD_PID")
  fi
  for pid in "${active_pids[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  for wait_step in $(seq 1 24); do
    local alive=0
    for pid in "${active_pids[@]}"; do
      kill -0 "$pid" 2>/dev/null && alive=1
    done
    [[ "$alive" == "0" ]] && break
    sleep 0.25
  done
  for pid in "${active_pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
  done
  ACTIVE_DOWNLOAD_PID=""
  exit 130
}
trap stop_background_jobs INT TERM HUP

# Phase 1: bounded parallel discovery. Batches guarantee that key slot N is used
# by at most one active pipeline, including on macOS's Bash 3.2 (no wait -n).
for entry in "${QUERIES[@]}"; do
  slug="${entry%%|*}"
  query="${entry#*|}"

  if [[ -n "$ONLY" && "$slug" != "$ONLY" ]]; then
    continue
  fi

  output_dir="$OUT_ROOT/$slug"
  final_list="$output_dir/hybrid_final_to_download.md"
  discovery_marker="$output_dir/.discovery_complete"
  download_marker="$output_dir/.download_complete"
  download_partial_marker="$output_dir/.download_partial"
  mkdir -p "$output_dir"

  if [[ "$FORCE" != "1" && -f "$download_marker" && ! -f "$download_partial_marker" && -s "$final_list" ]]; then
    printf '[skip complete] %s\n' "$slug"
    continue
  fi
  if [[ "$FORCE" != "1" && -s "$final_list" ]]; then
    touch "$discovery_marker"
    printf '[reuse discovery] %s\n' "$slug"
    continue
  fi

  rm -f "$discovery_marker" "$download_marker" "$download_partial_marker"
  # A forced rerun must not resume checkpoints from the previous attempt.
  if [[ "$FORCE" == "1" ]]; then
    rm -rf "$output_dir/.checkpoints"
  fi
  slot="${#DISCOVERY_PIDS[@]}"
  log_path="$output_dir/discovery.log"
  printf '[launch key-offset %d/%d] %s (log: %s)\n' \
    "$((slot + 1))" "$KEY_CONCURRENCY" "$slug" "$log_path"

  run_discovery "$slug" "$query" "$slot" >"$log_path" 2>&1 &
  DISCOVERY_PIDS+=("$!")
  DISCOVERY_SLUGS+=("$slug")
  DISCOVERY_LOGS+=("$log_path")

  if (( ${#DISCOVERY_PIDS[@]} == KEY_CONCURRENCY )); then
    wait_for_discovery_batch
  fi
done

if (( ${#DISCOVERY_PIDS[@]} > 0 )); then
  wait_for_discovery_batch
fi

# Keep the supervisor signal trap active through serialized downloads.
# Discard key material before starting the non-LLM download phase.
GC_KEYS=()
unset GC_KEY_POOL GENERAL_COMPUTE_API_KEY GENERAL_COMPUTE_API_KEYS GENERAL_COMPUTE_KEY_OFFSET

# Phase 2: downloader processes are serialized to avoid cross-process races in
# PDF names and shared metadata. Each downloader uses its own worker pool.
printf '\nStarting serialized PDF downloads (%d workers per downloader)...\n' \
  "$DOWNLOAD_WORKERS"
for entry in "${QUERIES[@]}"; do
  slug="${entry%%|*}"
  query="${entry#*|}"
  if [[ -n "$ONLY" && "$slug" != "$ONLY" ]]; then
    continue
  fi

  output_dir="$OUT_ROOT/$slug"
  final_list="$output_dir/hybrid_final_to_download.md"
  discovery_marker="$output_dir/.discovery_complete"
  download_marker="$output_dir/.download_complete"
  download_partial_marker="$output_dir/.download_partial"
  download_report="$output_dir/download_report.json"
  download_log="$output_dir/download.log"

  if [[ "$FORCE" != "1" && -f "$download_marker" && ! -f "$download_partial_marker" ]]; then
    printf '[skip download] %s\n' "$slug"
    continue
  fi
  if [[ ! -f "$discovery_marker" || ! -s "$final_list" ]]; then
    printf '[skip download: no completed discovery] %s\n' "$slug" >&2
    continue
  fi

  rm -f "$download_report"
  printf '[download] %s (log: %s)\n' "$slug" "$download_log"
  PYTHONUNBUFFERED=1 "$PYTHON_BIN" -u "$MAIN" download "$final_list" \
    --output-dir "$PDF_DIR" \
    --workers "$DOWNLOAD_WORKERS" \
    --hybrid-keywords "$query" \
    --hybrid-min-threshold "$FINAL_THRESHOLD" \
    "${DOWNLOAD_ONLY_ARGS[@]}" >"$download_log" 2>&1 &
  ACTIVE_DOWNLOAD_PID=$!
  wait "$ACTIVE_DOWNLOAD_PID"
  download_status=$?
  ACTIVE_DOWNLOAD_PID=""

  if (( download_status == 0 )); then
    report_status="unknown"
    if [[ -s "$download_report" ]]; then
      report_status="$("$PYTHON_BIN" - "$download_report" <<'PY_REPORT'
import json
import sys
try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        print((json.load(handle) or {}).get("status", "unknown"))
except Exception:
    print("unknown")
PY_REPORT
)"
    fi
    case "$report_status" in
      complete)
        touch "$download_marker"
        rm -f "$download_partial_marker"
        printf '[download pass complete] %s (status: complete)\n' "$slug"
        ;;
      partial)
        touch "$download_marker" "$download_partial_marker"
        printf '[download pass complete] %s (status: partial)\n' "$slug"
        ;;
      *)
        rm -f "$download_marker" "$download_partial_marker"
        failures+=("$slug:download-report")
        printf '[download failed] Invalid or missing report status %s: %s\n' \
          "$report_status" "$download_report" >&2
        tail -n 20 "$download_log" >&2 || true
        ;;
    esac
  else
    rm -f "$download_marker" "$download_partial_marker"
    failures+=("$slug:download")
    printf '[download failed] %s (status %d, log: %s)\n' \
      "$slug" "$download_status" "$download_log" >&2
    tail -n 20 "$download_log" >&2 || true
  fi

done

printf '\nRanked outputs and logs: %s\n' "$OUT_ROOT"
printf 'Downloaded PDFs: %s\n' "$PDF_DIR"
if (( ${#failures[@]} > 0 )); then
  printf 'Failed steps: %s\n' "${failures[*]}" >&2
  exit 1
fi
printf 'All selected discovery and download jobs completed.\n'

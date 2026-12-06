#!/usr/bin/env bash
# Discover and download literature for:
# "Transgene-Free Genome Editing in Vegetatively Propagated Crops:
#  Technologies, Regeneration Bottlenecks, and Global Regulatory Horizons"
#
# Execution model:
#   1. Run up to six scrape-hybrid --rank-only jobs concurrently.
#   2. Balance each concurrent job with a distinct starting key and full-pool fallback.
#   3. Write unbuffered live output to a discovery.log for each theme.
#   4. After discovery finishes, download PDFs serially by theme, with internal
#      downloader workers, to avoid races in the shared destination.
#   5. Never invoke ASTA or Feynman synthesis; PDF downloads ingest into
#      Research Wiki unless DOWNLOAD_ONLY=1.
#
# Run after other six-key Paper Agent jobs have finished:
#   /Users/vivekanandsirohi/Desktop/antigravity/paper_agent/scripts/run_vpc_searches.sh
#
# Useful overrides:
#   ONLY=14_potato bash .../run_vpc_searches.sh
#   FORCE=1 ONLY=14_potato bash .../run_vpc_searches.sh
#   STAGE2_NUM_RELATED=50 bash .../run_vpc_searches.sh
#   KEY_CONCURRENCY=3 bash .../run_vpc_searches.sh
#   WORKERS_PER_PIPELINE=1 bash .../run_vpc_searches.sh
#   PDF_DIR=/path/to/pdfs bash .../run_vpc_searches.sh
#   DOWNLOAD_ONLY=1 bash .../run_vpc_searches.sh
#   ALLOW_CONCURRENT=1 bash .../run_vpc_searches.sh  # not recommended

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
OUT_ROOT="${OUT_ROOT:-$PAPER_AGENT_ROOT/pipeline_output/vpc_transgene_free}"
PDF_DIR="${PDF_DIR:-$ROOT/data/vpc_transgene_free}"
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

# Prefer keys exported by the caller. Otherwise read the same .env files as
# Paper Agent. Values are captured silently and never printed or logged.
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

# Each entry is slug|research prompt. Prompts are scoped to minimize semantic
# overlap while covering the complete review and adjacent evidence required for
# a Research Wiki corpus.
QUERIES=(
  "01_landscape_definitions|Transgene-free, DNA-free, marker-free, and T-DNA-free CRISPR genome editing in vegetatively propagated and clonally propagated crops: definitions, delivery technologies, regeneration bottlenecks, crop outcomes, systematic reviews, and research roadmaps from foundational studies through 2026"
  "02_clonal_genetic_constraints|Why genome editing of vegetatively propagated crops requires direct modification of elite clones: heterozygosity, polyploidy, aneuploidy, sterility, self-incompatibility, inbreeding depression, cultivar identity, clonal degeneration, pathogen accumulation, and inability to segregate transgenes"
  "03_rnp_protoplast_delivery|DNA-free Cas9, Cas12a, and compact nuclease ribonucleoprotein delivery into plant protoplasts: PEG transfection, electroporation, lipofection, nuclear localization, guide formulation, RNP stability, editing efficiency, viability, and applications in vegetatively propagated crops"
  "04_protoplast_regeneration|Protoplast-to-plant regeneration in potato, cassava, banana, sweet potato, sugarcane, citrus, grapevine, strawberry, and apple: genotype dependence, donor tissue, enzyme digestion, osmolality, wall resynthesis, alginate or agarose culture, hormones, light, microcallus formation, and shoot regeneration"
  "05_biolistic_direct_tissue|DNA-free biolistic delivery of CRISPR ribonucleoproteins into embryogenic callus, somatic embryos, shoot meristems, and axillary buds of clonal and perennial crops: particle design, flow-guiding biolistics, editing efficiency, tissue damage, mosaicism, and clonal recovery"
  "06_transient_dna_agrobacterium|Selection-free transient plasmid and Agrobacterium delivery of CRISPR reagents in vegetatively propagated crops: transient expression, co-editing and short-term selection, T-DNA or plasmid-fragment integration risk, NHEJ capture, and recovery of transgene-free edited plants"
  "07_viral_vige_compact_editors|Virus-induced genome editing in vegetatively propagated crops using RNA viruses, geminiviral replicons, PVX, TRV, cassava and bamboo mosaic virus vectors, mobile guide RNAs, miniature Cas12f and TnpB nucleases: cargo limits, systemic meristem delivery, viral escape, persistence, and clearance"
  "08_nanocarrier_delivery|Nanocarrier-mediated transgene-free plant genome editing: lipid nanoparticles, cationic lipids, carbon nanotubes, gold and mesoporous silica nanoparticles, cell-penetrating peptides, exosome-like vesicles, and magnetofection for RNP or mRNA delivery across plant cell walls into intact clonal-crop tissues"
  "09_in_planta_morphogenic_regeneration|Tissue-culture-free and in planta genome editing for recalcitrant vegetatively propagated crops: cut-dip-budding, de novo meristem induction, GRF-GIF, Baby Boom, WUSCHEL, developmental regulators, transient morphogenic mRNA, direct organogenesis, and genotype-independent regeneration"
  "10_graft_mobile_editing|Graft-mediated and mobile-RNA genome editing in clonally propagated and perennial crops: movement of Cas proteins, RNPs, guide RNAs, tRNA-like and FT mobility signals from rootstock to scion meristems, edited axillary buds, transgene-free scion recovery, and biosafety"
  "11_somaclonal_variation_chimerism|Somaclonal variation and chimerism after plant genome editing and regeneration: chromosomal abnormalities, large deletions, transposons, epigenetic instability, multicellular shoot origin, sectorial mosaicism, single-cell embryogenesis, axillary-bud purification, and phenotypic stability in clonal crops"
  "12_polyploid_multiplex_editing|Multiplex and multi-allelic CRISPR editing in polyploid vegetatively propagated crops: tetraploid potato, hexaploid sweet potato, octaploid strawberry, aneuploid sugarcane, homoeolog-aware guide design, expanded PAM nucleases, allele dosage, high-fidelity editing, and deep genotyping"
  "13_base_prime_hdr|Transgene-free precision editing in vegetatively propagated crops using cytosine and adenine base editors, prime editors, Cas RNPs with single-stranded DNA donors, and homology-directed repair: precise allele replacement, targeted insertion, off-target byproducts, and regeneration"
  "14_potato|Transgene-free genome editing in potato using Cas9 or Cas12a RNPs and protoplast regeneration: multiallelic GBSS, SBE, vacuolar invertase and PPO editing; starch quality, cold-induced sweetening and acrylamide, late blight susceptibility genes, PVY and potato spindle tuber viroid Cas13 resistance, base editing, HDR, and elite cultivars"
  "15_cassava_yam|Transgene-free genome editing and regeneration in cassava and yam: protoplasts and somatic embryogenesis, GBSS and PTST1 starch modification, CYP79D1 and CYP79D2 cyanide reduction, cassava mosaic and brown streak disease resistance, eIF4E targets, geminivirus escape, landrace recalcitrance, and clonal field stability"
  "16_banana_plantain|Transgene-free genome editing in sterile triploid banana and plantain: Cavendish and AAB or ABB cultivars, Cas RNP protoplast systems, Fusarium wilt Tropical Race 4 susceptibility genes, CCD4 provitamin A enrichment, endogenous banana streak virus inactivation, HDR, embryogenic suspension regeneration, and field validation"
  "17_sweet_potato|Transgene-free genome editing in hexaploid sweet potato: multi-homoeolog RNP editing, IbGBSS1 amylose-free starch, eIF4E and Cas13 resistance to sweet potato virus disease including SPCSV RNase3 and SPFMV, quality and pigment pathways, protoplast regeneration, chimerism, and yield stability"
  "18_sugarcane|Transgene-free and transient genome editing in highly polyploid aneuploid sugarcane: biolistic or RNP delivery, COMT lignin reduction, LIGULELESS1 canopy architecture, dozens of allele edits, allele dosage and phenotype, multiplex guide design, genotyping, regeneration, biofuel traits, and agronomic performance"
  "19_citrus|Transgene-free genome editing in citrus using Cas9 or Cas12a RNPs, transient co-editing, mature-tissue transformation, lipid nanoparticles, and in planta morphogenic regulators: LOB1 effector-binding element editing for canker resistance, HLB targets, early flowering, regeneration, and transgene auditing"
  "20_grapevine_strawberry_apple|Transgene-free genome editing in grapevine, octaploid strawberry, apple, and other woody perennial fruit crops: MLO disease resistance, ripening and color regulators, post-harvest quality, Cas RNP protoplast and lipofection systems, geminiviral replicons, cultivar-dependent regeneration, and stable clonal propagation"
  "21_verification_offtarget_auditing|Analytical standards for proving transgene-free edited plants: PCR and qPCR across Cas, guide, marker and vector backbones; Southern blotting; junction capture; deep amplicon sequencing; long-read and whole-genome sequencing; off-target mutations; structural variants; foreign-DNA integration; mosaicism; and viral-vector clearance"
  "22_global_regulation|Global regulation of transgene-free genome-edited vegetatively propagated crops through 2026: SDN-1, SDN-2 and SDN-3 classifications, product-based versus process-based oversight, EU Category 1 NGT rules, and policies in the United States, Canada, Latin America, United Kingdom, Japan, Australia, India, China, and Southeast Asia"
  "23_socioeconomics_ip_adoption|Socioeconomic deployment of transgene-free edited clonal crops: regulatory cost and time, consumer and farmer acceptance, public-sector and SME breeding, smallholder tropical staples, tissue-culture infrastructure, public-private partnerships, intellectual property and freedom to operate, humanitarian licensing, patent pools, and equitable access"
  "24_de_novo_domestication_gs|De novo domestication and breeding integration for vegetatively propagated crops: multiplex editing of diploid wild relatives, self-incompatibility, glycoalkaloid or cyanogenic toxicity, day-neutral tuberization, fruit and root size, disease resistance, true-seed and diploid hybrid systems, genomic selection, and CRISPR precision polishing of elite clones"
)

SELECTED_QUERY_COUNT=0
for entry in "${QUERIES[@]}"; do
  slug="${entry%%|*}"
  if [[ -z "$ONLY" || "$slug" == "$ONLY" ]]; then
    SELECTED_QUERY_COUNT=$((SELECTED_QUERY_COUNT + 1))
  fi
done
if (( SELECTED_QUERY_COUNT == 0 )); then
  printf 'No curated VPC theme matches ONLY=%s.\n' "${ONLY:-<empty>}" >&2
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
  # Only the first pipeline of each batch may use Semantic Scholar: every
  # process loads the same S2 keys with its own 1.1 s/key throttle, so parallel
  # pipelines exceed the ~1 RPS/key limit (~5.5 req/s per key at 6-way
  # concurrency), burn 429s, and mark the keys dead for the whole run. TinyFish
  # and OpenAlex remain enabled on every pipeline. SEMANTIC_SCHOLAR_ENABLED is
  # still honoured as a global kill-switch.
  if (( key_offset == 0 )); then
    export SEMANTIC_SCHOLAR_ENABLED="${SEMANTIC_SCHOLAR_ENABLED:-true}"
  else
    export SEMANTIC_SCHOLAR_ENABLED="false"
  fi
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

# Phase 1: bounded parallel discovery. Batch scheduling is compatible with the
# macOS system Bash 3.2 and guarantees one active job per starting-key offset.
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
# Discard key material before the non-LLM download phase.
GC_KEYS=()
unset GC_KEY_POOL GENERAL_COMPUTE_API_KEY GENERAL_COMPUTE_API_KEYS GENERAL_COMPUTE_KEY_OFFSET

# Phase 2: serialize downloader processes to protect PDF names and shared
# metadata. Each process still downloads several papers concurrently.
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
printf 'All selected VPC discovery and download jobs completed.\n'

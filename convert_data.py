# convert_data.py
# Run this ONCE before training.
# Reads your raw DB export files and converts all JSON strings
# to proper nested JSON, saving clean versions ready for train.py
#
# Usage:
#   python convert_data.py
#
# Input files (data/ folder):
#   snapshots_raw.json   — your raw snapshots with ce/pe as JSON strings
#   participant_raw.json — your raw participant data with data as JSON string
#   spot.json            — spot candles (already clean, no conversion needed)
#
# Output files (data/ folder):
#   snapshots.json       — clean, ready for train.py
#   participant.json     — clean, ready for train.py

import json
import sys
from pathlib import Path


def decode_value(val):
    if isinstance(val, str):
        stripped = val.strip()
        if stripped.startswith(('{', '[')):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                try:
                    return json.loads(json.loads(f'"{stripped}"'))
                except Exception:
                    print(f"  Warning: could not decode: {stripped[:80]}...")
                    return val
    return val


INT_FIELDS   = {"strike"}
FLOAT_FIELDS = {"ltp", "vol", "dchange", "tbuy", "tsell", "oi", "poi"}

def cast_option_row(row):
    out = {}
    for k, v in row.items():
        if k in INT_FIELDS:
            try:
                out[k] = int(float(str(v).strip() or 0))
            except (ValueError, TypeError):
                out[k] = 0
        elif k in FLOAT_FIELDS:
            try:
                out[k] = float(str(v).strip() or 0)
            except (ValueError, TypeError):
                out[k] = 0.0
        else:
            out[k] = v
    return out

def cast_chain(chain):
    return [cast_option_row(row) for row in chain]


PART_FLOAT_FIELDS = {
    "buy_contracts", "buy_crore", "sell_contracts",
    "sell_crore", "day_end_oi", "day_end_crore"
}

def cast_participant_section(section):
    out = {}
    for k, v in section.items():
        if k in PART_FLOAT_FIELDS:
            try:
                out[k] = float(str(v).strip().replace(",", "") or 0)
            except (ValueError, TypeError):
                out[k] = 0.0
        else:
            out[k] = v
    return out

def cast_participant_data(data):
    out = {}
    for k, v in data.items():
        out[k] = cast_participant_section(v) if isinstance(v, dict) else v
    return out


SPOT_FLOAT_FIELDS = {"open", "high", "low", "close"}

def cast_spot_row(row):
    out = {}
    for k, v in row.items():
        if k in SPOT_FLOAT_FIELDS:
            try:
                out[k] = float(str(v).strip() or 0)
            except (ValueError, TypeError):
                out[k] = 0.0
        else:
            out[k] = v
    return out


# ── Strike filter settings ──────────────────────────────────────
# Keep only strikes within N steps of ATM with meaningful OI.
# Far OTM strikes have near-zero OI and add noise to the model.
STRIKE_STEP       = 50    # Nifty strike interval
ATM_WINDOW        = 20    # keep ATM ± 20 strikes (±1000 pts)
MIN_OI_THRESHOLD  = 10    # drop strikes where BOTH ce_oi and pe_oi < this


def find_atm(ce: list, pe: list) -> float:
    """
    ATM = strike where |ce_ltp - pe_ltp| is smallest.
    Falls back to median strike if LTPs are zero.
    """
    best_strike = None
    best_diff   = float("inf")
    for c, p in zip(ce, pe):
        if c["strike"] != p["strike"]:
            continue
        diff = abs(c["ltp"] - p["ltp"])
        if diff < best_diff:
            best_diff   = diff
            best_strike = c["strike"]
    if best_strike is None:
        strikes = sorted(set(r["strike"] for r in ce))
        best_strike = strikes[len(strikes) // 2]
    return best_strike


def filter_strikes(ce: list, pe: list) -> tuple:
    """
    1. Find ATM from ltp parity.
    2. Keep only ATM ± ATM_WINDOW strikes.
    3. Drop strikes where both ce_oi and pe_oi < MIN_OI_THRESHOLD
       (these are illiquid far-OTM strikes — pure noise).
    """
    atm = find_atm(ce, pe)
    lo  = atm - ATM_WINDOW * STRIKE_STEP
    hi  = atm + ATM_WINDOW * STRIKE_STEP

    # Build lookup for pe by strike
    pe_by_strike = {r["strike"]: r for r in pe}

    ce_out, pe_out = [], []
    for c in ce:
        s = c["strike"]
        if s < lo or s > hi:
            continue
        p = pe_by_strike.get(s)
        if p is None:
            continue
        # Drop if both sides are illiquid
        if c["oi"] < MIN_OI_THRESHOLD and p["oi"] < MIN_OI_THRESHOLD:
            continue
        ce_out.append(c)
        pe_out.append(p)

    return ce_out, pe_out


def convert_snapshots(input_path, output_path):
    print(f"Converting snapshots: {input_path} -> {output_path}")
    with open(input_path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        print("Error: snapshots file must be a JSON array.")
        sys.exit(1)

    cleaned, errors, total_strikes_before, total_strikes_after = [], 0, 0, 0
    for i, snap in enumerate(raw):
        try:
            out = {}
            out["created_at"] = snap.get("created_at") or snap.get("timestamp")
            if not out["created_at"]:
                errors += 1; continue
            out["ex_date"] = snap.get("ex_date") or snap.get("expiry_date")
            if not out["ex_date"]:
                errors += 1; continue

            ce = cast_chain(decode_value(snap.get("ce")))
            pe = cast_chain(decode_value(snap.get("pe")))
            if not ce or not pe:
                errors += 1; continue

            required = {"strike", "ltp", "oi"}
            if not required.issubset(set(ce[0].keys())):
                errors += 1; continue
            if not required.issubset(set(pe[0].keys())):
                errors += 1; continue

            total_strikes_before += len(ce)

            # Filter to ATM window with meaningful OI
            ce, pe = filter_strikes(ce, pe)
            if len(ce) < 5:
                # If fewer than 5 strikes remain something is wrong — skip
                errors += 1; continue

            total_strikes_after += len(ce)
            out["ce"] = ce
            out["pe"] = pe
            cleaned.append(out)
        except Exception as e:
            print(f"  Skipped {snap.get('created_at', i)}: {e}")
            errors += 1

    avg_before = total_strikes_before // max(len(cleaned), 1)
    avg_after  = total_strikes_after  // max(len(cleaned), 1)
    print(f"  Done  : {len(cleaned)} valid snapshots, {errors} skipped")
    print(f"  Strikes per snapshot: {avg_before} -> {avg_after} (after ATM filter)")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False)
    print(f"  Saved -> {output_path}\n")
    return len(cleaned)


def convert_participant(input_path, output_path):
    print(f"Converting participant: {input_path} -> {output_path}")
    with open(input_path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        if isinstance(raw, dict):
            raw = [{"date": k, "data": v} for k, v in raw.items()]
        else:
            print("Error: participant file must be array or object.")
            sys.exit(1)

    cleaned, errors = [], 0
    for i, item in enumerate(raw):
        try:
            out = {}
            out["date"] = item.get("date") or item.get("trade_date")
            if not out["date"]:
                errors += 1; continue
            data = decode_value(item.get("data") or item.get("participant_data")) or item
            if not isinstance(data, dict):
                errors += 1; continue
            if "index_options" not in data and "index_options" in item:
                data = item
            out["data"] = cast_participant_data(data)
            cleaned.append(out)
        except Exception as e:
            print(f"  Row {i}: {e}, skipping")
            errors += 1

    print(f"  Done: {len(cleaned)} valid, {errors} skipped")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False)
    print(f"  Saved -> {output_path}\n")
    return len(cleaned)


def convert_spot(path):
    print(f"Casting spot candles: {path}")
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        casted = [cast_spot_row(row) for row in raw]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(casted, f, ensure_ascii=False)
        print(f"  OK -- {len(casted)} candles cast\n")
    except FileNotFoundError:
        print(f"  Warning: {path} not found -- spot features will be zero\n")
    except Exception as e:
        print(f"  Error: {e}\n")


def main():
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    print("=" * 55)
    print("Data converter")
    print("=" * 55 + "\n")

    snap_in  = data_dir / "snapshots_raw.json"
    snap_out = data_dir / "snapshots.json"
    if not snap_in.exists():
        if snap_out.exists():
            print("snapshots.json found -- converting in-place\n")
            snap_in = snap_out
        else:
            print("Error: data/snapshots_raw.json not found.")
            sys.exit(1)
    n_snaps = convert_snapshots(str(snap_in), str(snap_out))

    part_in  = data_dir / "participant_raw.json"
    part_out = data_dir / "participant.json"
    if not part_in.exists():
        if part_out.exists():
            print("participant.json found -- converting in-place\n")
            part_in = part_out
        else:
            print("Warning: participant data not found\n")
            part_in = None
    if part_in:
        convert_participant(str(part_in), str(part_out))

    convert_spot(str(data_dir / "spot.json"))

    print("=" * 55)
    print(f"Conversion complete.  {n_snaps} snapshots ready.")
    print("Next step:  python train.py")
    print("=" * 55)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Benchmark — End-to-End MPC / MuSig2 / ZK Prover Blinding-Scalar Cryptanalysis
Paired with Constant-Time Defensive Controls (Local CPU, Pure GMP-LLL).

STRICT SAFETY & KEY-FREE COMPLIANCE:
  - LOCAL_SYNTHETIC_BENCHMARK = True: 100% fresh local throwaway synthetic keys ONLY.
  - Zero real/mainnet/external public keys or signatures are touched.
  - Every vulnerability proof is paired with BOTH a legacy-auditor control (FAIL)
    AND a constant-time / spec-compliant defensive control (IMMUNE).

Benchmarks:
  1. Simulated Multiplicative-2PC ECDSA (Lindell'17 / DKLS, secp256k1 & BLS12-381):
     - Joint nonce k = k_A * k_B mod n looks 100% uniform to external observers (w=1 FAILS).
     - Corrupted co-signer A knows k_A and multiplies by w_i = w_lift * k_{A,i}^{-1} mod n
       to unmask honest Party B's 1-limb leak (e.g., 7b LSB / 8b GLV LSB) -> recovers
       Party B's secret share d_B and full joint key d = d_A + d_B on Row 1 in < 0.5s!
     - Defensive control: Party B uses branchless constant-time Joye-Tunstall GLV (GLV-Model)
       -> 0 bits leaked -> CLEAN_IMMUNE!

  2. Simulated BIP-327 MuSig2 / FROST Correlated Multi-Nonce (secp256k1 BIP-340 Schnorr):
     - Joint nonce k_i = r_{1,i} + b_i * r_{2,i} mod n with public SHA-256 binding factor b_i.
     - Under buggy GLV-rotated nonce pair r_2 = lam * r_1 + delta (with 8b LSB on r_1),
       marginal k_i looks 100% uniform (w=1 and w=W1 BOTH FAIL!), yet per-signature
       public lift w_i = 2^-8 * (1 + b_i * lam)^{-1} mod n cancels b_i identically and
       recovers the exact 256-bit joint Taproot secret key on Row 1 in < 0.3s!
     - Defensive control: spec-compliant BIP-327 independent (r_1, r_2) -> CLEAN_IMMUNE!

  3. Simulated ZK Prover Blinding-Scalar Timing-Filter Benchmark (BLS12-381 G1, BLS12-377, BW6-761):
     - Realistic 1-bit timing filter (H2(2^-8) = 0.03687 bits/trace — 3.25x below 0.12 b/trace!)
       exploiting the ZK 2-Adicity Curse (v2 = 32, 47, 46) recovers full 255b/253b/377b
       secret on Row 1, while branchless constant-time GLV-LSB / GLV-Model (0.000 b/trace) is 100% IMMUNE!
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "benchmarks"

ROOT = Path(__file__).resolve().parents[2]
RECEIPTS_DIR = Path(__file__).resolve().parents[1] / "receipts"
sys.path.insert(0, str(RECEIPTS_DIR))

from .oncurve_multicurve_solinas import (  # noqa: E402
    BLS377_B,
    BLS377_G,
    BLS377_N,
    BLS377_P,
    BW6_B,
    BW6_G,
    BW6_N,
    BW6_P,
    build_gmp_lll_lib,
    ec_add_weierstrass,
    ec_mul_weierstrass_fast,
    solve_hnp_const,
    solve_hnp_per_sig,
)
from . import config as C  # noqa: E402
from . import curves as cv  # noqa: E402

LOCAL_SYNTHETIC_BENCHMARK = True
OUT_PATH = RECEIPTS_DIR / "timing_filter_and_2pc_defenses.json"

N_S = C.N_SECP
P_S = C.P_SECP
G_S = (C.GX_SECP, C.GY_SECP)
LAM_S = C.LAM_SECP

BLS381_P = 0x1A0111EA397FE69A4B1BA7B6434BACD764774B84F38512BF6730D2A0F6B0F6241EABFFFEB153FFFFB9FEFFFFFFFFAAAB
BLS381_N = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
BLS381_B = 4
BLS381_G = (
    0x17F1D3A73197D7942695638C4FA9AC0FC3688C4F9774B905A14E3A3F171BAC586C55E83FF97A1AEFFB3AF00ADB22C6BB,
    0x08B3F481E3AAA0F1A09E30ED741D8AE4FCF5E095D5D00AF600DB18CB2C04B3EDD03CC744A2888AE40CAA232946C5E7E1,
)


def _smod(x: int, n: int) -> int:
    x %= n
    return x - n if x > n // 2 else x


def _H2(p: float) -> float:
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def best_zk_2adic_w(n_mod: int, e_bits: int):
    lams = cv._glv_lambda_candidates(n_mod)
    v1, v2, lam = cv.canonical_glv_basis(n_mod, lams[0])
    w1, w2 = v1[0] % n_mod, v2[0] % n_mod
    B = math.isqrt(n_mod) // 2
    best = (-1.0, 1, lam, B)
    inv2e = pow(1 << e_bits, -1, n_mod)
    for wb in (w1, w2, (w1 + w2) % n_mod, (w1 - w2) % n_mod):
        wt = (inv2e * wb) % n_mod
        c1 = abs(_smod(wt * (1 << e_bits), n_mod)) * (B / float(1 << e_bits)) / n_mod
        c2 = abs(_smod(wt * lam, n_mod)) * B / n_mod
        ee = -math.log2(math.sqrt(12.0 * (c1 * c1 + c2 * c2) / 3.0))
        if ee > best[0]:
            best = (ee, wt, lam, B)
    return best


def main():
    assert LOCAL_SYNTHETIC_BENCHMARK
    t_all = time.time()
    lib = build_gmp_lll_lib()
    res = {
        "wave": "Benchmark",
        "safety": {
            "local_synthetic_benchmark": True,
            "mainnet_data_touched": False,
            "paired_defensive_controls": True,
        },
        "exp_multiplicative_2pc_ecdsa": {},
        "exp_musig2_correlated_multinonce": {},
        "exp_hnp_timing_timing_filter": {},
    }

    print("=" * 78)
    print("Benchmark — MPC (LINDELL'17/DKLS), MuSig2 & ZK BLINDING + DEFENSIVE CONTROLS")
    print("=" * 78, flush=True)

    # -------------------------------------------------------------------------
    # Experiment: Multiplicative-2PC ECDSA (Lindell'17 / DKLS) on secp256k1 & BLS12-381
    # -------------------------------------------------------------------------
    print("\n--- Experiment: MULTIPLICATIVE-2PC ECDSA (CORRUPTED CO-SIGNER A vs PARTY B) ---", flush=True)
    # 1A. secp256k1: d = d_A + d_B mod N_S; joint nonce k_i = k_{A,i} * k_{B,i} mod N_S!
    # Honest Party B has 8-bit LSB leak on k_B (k_B = 256 * k_B'); Party A's k_A is 100% uniform!
    rng = random.Random(37001)
    d_A = rng.randrange(1, N_S - 1)
    d_B = rng.randrange(1, N_S - 1)
    d_joint = (d_A + d_B) % N_S
    Q_joint = ec_mul_weierstrass_fast(d_joint, G_S, P_S, 0, 7)
    M_2pc = 56
    u_l, t_l, kA_l = [], [], []
    u_ct, t_ct, kA_ct = [], [], []
    for i in range(M_2pc):
        k_A = rng.randrange(1, N_S - 1)
        k_B_leak = rng.randrange(1, N_S >> 8) << 8  # 8-bit LSB leak on Party B's share!
        k_B_ct = rng.randrange(1, N_S - 1)          # GLV-Model constant-time control!
        for is_ct, kB in ((False, k_B_leak), (True, k_B_ct)):
            k_tot = (k_A * kB) % N_S
            R = ec_mul_weierstrass_fast(k_tot, G_S, P_S, 0, 7)
            r = R[0] % N_S
            z = rng.randrange(1, N_S - 1)
            s = (pow(k_tot, -1, N_S) * (z + r * d_joint)) % N_S
            if s > N_S // 2:
                s = N_S - s
            sinv = pow(s, -1, N_S)
            u_v, t_v = (z * sinv) % N_S, (r * sinv) % N_S
            if i == 0:
                Rv = ec_add_weierstrass(
                    ec_mul_weierstrass_fast(u_v, G_S, P_S, 0, 7),
                    ec_mul_weierstrass_fast(t_v, Q_joint, P_S, 0, 7),
                    P_S, 0,
                )
                assert Rv is not None and (Rv[0] % N_S) == r
            if is_ct:
                u_ct.append(u_v); t_ct.append(t_v); kA_ct.append(k_A)
            else:
                u_l.append(u_v); t_l.append(t_v); kA_l.append(k_A)

    # Corrupted Party A knows k_A -> per-sig multiplier w_i = 2^-8 * k_{A,i}^{-1} mod N_S!
    inv256 = pow(256, -1, N_S)
    w_cosig = [(inv256 * pow(ka, -1, N_S)) % N_S for ka in kA_l]
    w_cosig_ct = [(inv256 * pow(ka, -1, N_S)) % N_S for ka in kA_ct]
    r_2pc_atk = solve_hnp_per_sig(lib, N_S, u_l, t_l, w_cosig, [0] * M_2pc, 6.8, d_joint, m_sig=52)
    r_2pc_ext = solve_hnp_const(lib, N_S, u_l, t_l, inv256, 6.8, d_joint, m_sig=52)
    r_2pc_ct = solve_hnp_per_sig(lib, N_S, u_ct, t_ct, w_cosig_ct, [0] * M_2pc, 6.8, d_joint, m_sig=52)
    res["exp_multiplicative_2pc_ecdsa"]["secp256k1_lindell17_dkls"] = {
        "leak": "Party B k_B 8-bit LSB leak masked by uniform Party A k_A (k = k_A * k_B mod n)",
        "attack_corrupted_cosigner_A": r_2pc_atk,
        "control_external_observer_no_kA": r_2pc_ext,
        "control_partyB_glv_model_const_time": r_2pc_ct,
    }
    print(
        f"  [1A secp256k1 2PC Lindell/DKLS] cosigner_atk={r_2pc_atk['recovered']} (row {r_2pc_atk['win_row']}, {r_2pc_atk['elapsed_s']}s) "
        f"| ext_obs={r_2pc_ext['recovered']} | glv_model_CT_ctrl={r_2pc_ct['recovered']}",
        flush=True,
    )

    # 1B. BLS12-381 G1 2PC threshold signing: Party B has 1-limb GLV k1_lsb_8b leak!
    ee_bls, w_bls8, lam_bls, B_bls = best_zk_2adic_w(BLS381_N, 8)
    rng_b = random.Random(37002)
    d_bA, d_bB = rng_b.randrange(1, BLS381_N - 1), rng_b.randrange(1, BLS381_N - 1)
    d_bj = (d_bA + d_bB) % BLS381_N
    u_bl, t_bl, kA_bl, u_bct, t_bct, kA_bct = [], [], [], [], [], []
    for i in range(52):
        k_A = rng_b.randrange(1, BLS381_N - 1)
        k_B_lk = ((rng_b.randrange(-(B_bls >> 8), (B_bls >> 8) + 1) << 8)
                  + lam_bls * rng_b.randrange(-B_bls, B_bls + 1)) % BLS381_N or 1
        k_B_ct = rng_b.randrange(1, BLS381_N - 1)
        for is_ct, kB in ((False, k_B_lk), (True, k_B_ct)):
            k_tot = (k_A * kB) % BLS381_N
            R = ec_mul_weierstrass_fast(k_tot, BLS381_G, BLS381_P, 0, BLS381_B)
            r = R[0] % BLS381_N
            z = rng_b.randrange(1, BLS381_N - 1)
            s = (pow(k_tot, -1, BLS381_N) * (z + r * d_bj)) % BLS381_N
            sinv = pow(s, -1, BLS381_N)
            if is_ct:
                u_bct.append((z * sinv) % BLS381_N); t_bct.append((r * sinv) % BLS381_N); kA_bct.append(k_A)
            else:
                u_bl.append((z * sinv) % BLS381_N); t_bl.append((r * sinv) % BLS381_N); kA_bl.append(k_A)
    w_bls_cosig = [(w_bls8 * pow(ka, -1, BLS381_N)) % BLS381_N for ka in kA_bl]
    w_bls_cosig_ct = [(w_bls8 * pow(ka, -1, BLS381_N)) % BLS381_N for ka in kA_bct]
    r_b2pc_atk = solve_hnp_per_sig(lib, BLS381_N, u_bl, t_bl, w_bls_cosig, [0] * 52, ee_bls - 0.5, d_bj, m_sig=48)
    r_b2pc_ext = solve_hnp_const(lib, BLS381_N, u_bl, t_bl, w_bls8, ee_bls - 0.5, d_bj, m_sig=48)
    r_b2pc_ct = solve_hnp_per_sig(lib, BLS381_N, u_bct, t_bct, w_bls_cosig_ct, [0] * 52, ee_bls - 0.5, d_bj, m_sig=48)
    res["exp_multiplicative_2pc_ecdsa"]["bls12_381_g1_2pc_glv"] = {
        "e_eff": round(ee_bls, 3),
        "attack_corrupted_cosigner_A": r_b2pc_atk,
        "control_external_observer": r_b2pc_ext,
        "control_partyB_const_time": r_b2pc_ct,
    }
    print(
        f"  [1B BLS12-381 G1 2PC GLV 8b]    cosigner_atk={r_b2pc_atk['recovered']} (row {r_b2pc_atk['win_row']}, {r_b2pc_atk['elapsed_s']}s) "
        f"| ext_obs={r_b2pc_ext['recovered']} | CT_ctrl={r_b2pc_ct['recovered']}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Experiment: BIP-327 MuSig2 / FROST Correlated Multi-Nonce (secp256k1 BIP-340)
    # -------------------------------------------------------------------------
    print("\n--- Experiment: BIP-327 MuSig2 / FROST CORRELATED MULTI-NONCE (BIP-340 SCHNORR) ---", flush=True)
    rng_m = random.Random(37003)
    d_mu = rng_m.randrange(1, N_S - 1)
    Q_mu = ec_mul_weierstrass_fast(d_mu, G_S, P_S, 0, 7)
    # Buggy hardware signer sets r2 = LAM_S * r1 (GLV-derived 2nd nonce!) with 8b LSB leak on r1!
    # Joint MuSig2 nonce k_i = r_{1,i} + b_i * r_{2,i} = (1 + b_i * LAM_S) * r_{1,i} mod N_S!
    # Public binding coefficient b_i = H(R1, R2, msg) is known to EVERY verifier!
    M_mu = 56
    u_mu, t_mu, w_mu = [], [], []
    u_mu_ct, t_mu_ct, w_mu_ct = [], [], []
    for i in range(M_mu):
        r1 = rng_m.randrange(1, N_S >> 8) << 8
        r2_bug = (LAM_S * r1) % N_S
        r2_spec = rng_m.randrange(1, N_S - 1)  # BIP-327 spec-compliant independent r2!
        b_i = int.from_bytes(hashlib.sha256(f"MuSig2/noncecoef:{i}".encode()).digest(), "big") % N_S
        w_cancel = (inv256 * pow((1 + b_i * LAM_S) % N_S, -1, N_S)) % N_S
        for is_spec, r2 in ((False, r2_bug), (True, r2_spec)):
            k_i = (r1 + b_i * r2) % N_S
            R = ec_mul_weierstrass_fast(k_i, G_S, P_S, 0, 7)
            # BIP-340 even-y normalization: negate k if y(R) is odd!
            k_eff = (-k_i) % N_S if (R[1] & 1) else k_i
            e_i = int.from_bytes(hashlib.sha256(f"BIP0340/challenge:{R[0]}:{i}".encode()).digest(), "big") % N_S
            s_i = (k_eff + e_i * d_mu) % N_S
            if is_spec:
                u_mu_ct.append(s_i); t_mu_ct.append((-e_i) % N_S); w_mu_ct.append(w_cancel)
            else:
                u_mu.append(s_i); t_mu.append((-e_i) % N_S); w_mu.append(w_cancel)

    r_mu_atk = solve_hnp_per_sig(lib, N_S, u_mu, t_mu, w_mu, [0] * M_mu, 6.8, d_mu, m_sig=52)
    r_mu_leg = solve_hnp_const(lib, N_S, u_mu, t_mu, inv256, 6.8, d_mu, m_sig=52)
    r_mu_ct = solve_hnp_per_sig(lib, N_S, u_mu_ct, t_mu_ct, w_mu_ct, [0] * M_mu, 6.8, d_mu, m_sig=52)
    res["exp_musig2_correlated_multinonce"]["secp256k1_bip327_bip340"] = {
        "leak": "Correlated MuSig2 nonce pair r2 = lam*r1 with 8b LSB on r1 + BIP-340 even-y flips",
        "attack_public_binding_cancel": r_mu_atk,
        "control_naive_w_inv256": r_mu_leg,
        "control_bip327_independent_nonces": r_mu_ct,
    }
    print(
        f"  [2 MuSig2 BIP-327 GLV-corr]     public_atk={r_mu_atk['recovered']} (row {r_mu_atk['win_row']}, {r_mu_atk['elapsed_s']}s) "
        f"| naive_ctrl={r_mu_leg['recovered']} | bip327_spec_ctrl={r_mu_ct['recovered']}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Experiment: ZK Prover Blinding-Scalar Timing-Filter (0.03687 bits/trace!)
    #   across BLS12-381 G1 (v2=32), BLS12-377 (v2=47), BW6-761 (v2=46)
    #   vs Constant-Time Branchless GLV-LSB / GLV-Model (0.000 bits/trace -> IMMUNE!)
    # -------------------------------------------------------------------------
    print("\n--- Experiment: ZK BLINDING-SCALAR TIMING FILTER (0.03687 b/trace) vs GLV-Model ---", flush=True)
    bpt = round(_H2(1.0 / 256.0), 5)
    for cname, p_c, b_c, n_c, G_c, m_need in [
        ("bls12_381_g1", BLS381_P, BLS381_B, BLS381_N, BLS381_G, 48),
        ("bls12_377",    BLS377_P, BLS377_B, BLS377_N, BLS377_G, 48),
        ("bw6_761",      BW6_P,    BW6_B,    BW6_N,    BW6_G,    76),
    ]:
        ee_z, w_z, lam_z, B_z = best_zk_2adic_w(n_c, 8)
        rng_z = random.Random(37100 + m_need + (n_c & 0xFFFF))
        d_z = rng_z.randrange(1, n_c - 1)
        M_tot = 0
        u_z, t_z = [], []
        while len(u_z) < m_need + 4:
            M_tot += 1
            k1 = rng_z.randrange(-B_z, B_z + 1)
            if (k1 & 255) != 0:
                continue  # 1-bit timing filter (prob 1/256 -> 0.03687 bits/trace!)
            k2 = rng_z.randrange(-B_z, B_z + 1)
            k = (k1 + lam_z * k2) % n_c or 1
            R = ec_mul_weierstrass_fast(k, G_c, p_c, 0, b_c)
            r = R[0] % n_c
            z = rng_z.randrange(1, n_c - 1)
            s = (pow(k, -1, n_c) * (z + r * d_z)) % n_c
            sinv = pow(s, -1, n_c)
            u_z.append((z * sinv) % n_c); t_z.append((r * sinv) % n_c)
        # Constant-time control (0.000 bits/trace -> completely uniform blinding scalars!)
        u_zct, t_zct = [], []
        for _ in range(m_need + 4):
            k = rng_z.randrange(1, n_c - 1)
            R = ec_mul_weierstrass_fast(k, G_c, p_c, 0, b_c)
            r = R[0] % n_c
            z = rng_z.randrange(1, n_c - 1)
            s = (pow(k, -1, n_c) * (z + r * d_z)) % n_c
            sinv = pow(s, -1, n_c)
            u_zct.append((z * sinv) % n_c); t_zct.append((r * sinv) % n_c)

        r_atk = solve_hnp_const(lib, n_c, u_z, t_z, w_z, ee_z - 0.5, d_z, m_sig=m_need)
        r_leg = solve_hnp_const(lib, n_c, u_z, t_z, 1, ee_z - 0.5, d_z, m_sig=m_need)
        r_ct = solve_hnp_const(lib, n_c, u_zct, t_zct, w_z, ee_z - 0.5, d_z, m_sig=m_need)
        res["exp_hnp_timing_timing_filter"][cname] = {
            "bits_per_trace": bpt, "M_total_traces": M_tot, "M_filtered": len(u_z),
            "e_eff": round(ee_z, 3),
            "attack_2adic_filter": r_atk,
            "control_legacy_w1": r_leg,
            "control_joye_tunstall_const_time": r_ct,
        }
        print(
            f"  [3 {cname:<12}] {bpt:.5f} b/trace (M_tot={M_tot:,}->{len(u_z)}) e_eff={ee_z:.3f}b | "
            f"atk={r_atk['recovered']} (row {r_atk['win_row']}, {r_atk['elapsed_s']}s) "
            f"| leg={r_leg['recovered']} | glv_model_CT={r_ct['recovered']}",
            flush=True,
        )

    res["total_elapsed_s"] = round(time.time() - t_all, 2)
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\n[DONE] Benchmark complete in {res['total_elapsed_s']}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

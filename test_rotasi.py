"""Uji otomatis: python -m pytest -q"""
import math
import rotasi as ro

CFG = ro.muat_config("config.json")
P0 = ro.params_dari_config(CFG)


def test_menggelinding_cocok_analitik():
    p = ro.ubah(P0, c_drag=0.0)
    assert abs(ro.simulasi(p)["t_L"] - ro.analitik_ideal(p)["t_L"]) < 1e-9


def test_hambatan_udara_cocok_tanh():
    h = ro.simulasi(P0)
    assert abs(h["t_L"] - ro.analitik_drag(P0, 0)["t_L"]) < 1e-9


def test_neraca_energi_selip():
    p = ro.ubah(P0, theta_deg=50.0)
    h = ro.simulasi(p)
    assert abs(ro.residu_energi(p, h)).max() < 1e-9


def test_sudut_kritis_bola_2_per_7():
    # mu_min = (2/7) tan(th) untuk bola pejal (k = 2/5)
    assert abs(ro.mu_min(0.4, 30.0) - (2 / 7) * math.tan(math.radians(30.0))) < 1e-12


def test_selip_percepatan_tidak_bergantung_k():
    a1 = ro.analitik_selip(ro.ubah(P0, k=1.0, theta_deg=50.0))["a"]
    a2 = ro.analitik_selip(ro.ubah(P0, k=0.4, theta_deg=50.0))["a"]
    assert abs(a1 - a2) < 1e-12


def test_massa_radius_tidak_mempengaruhi_tanpa_udara():
    t1 = ro.simulasi(ro.ubah(P0, c_drag=0.0, M=0.2, R=0.015))["t_L"]
    t2 = ro.simulasi(ro.ubah(P0, c_drag=0.0, M=1.0, R=0.040))["t_L"]
    assert abs(t1 - t2) < 1e-9

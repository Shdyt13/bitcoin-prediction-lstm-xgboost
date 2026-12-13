# ---------------------------------------------------------
# Copyright (c) Shdyt13
# ---------------------------------------------------------
import pandas as pd

class DataFormatError(ValueError):
    """Raised when the input CSV is missing expected columns or has no usable rows."""

def _find_column(df, candidates):
    """Mengembalikan kolom pertama yang cocok dari daftar kandidat."""
    for name in candidates:
        if name in df.columns:
            return name
    raise DataFormatError(
        f"Could not find any of the expected columns {candidates}. "
        f"Columns found in file: {list(df.columns)}"
    )

def _clean_currency_column(series):
    """Membersihkan nilai mata uang dan mengubahnya menjadi float."""
    cleaned = (
        series.astype(str)
        .str.replace(r"[^\d,.\-]", "", regex=True)  # drop "Rp", spaces, stray letters
        .str.replace(",", "", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


# ==========================================
# === PRA-PEMROSESAN DATA ===
# ==========================================
def clean_bitcoin_data(filepath):
    """Membaca, membersihkan, mengurutkan, dan memvalidasi data Bitcoin dari CSV."""
    try:
        df = pd.read_csv(filepath, sep=None, engine="python")
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise DataFormatError(f"Could not parse CSV at '{filepath}': {exc}") from exc

    if df.empty:
        raise DataFormatError(f"CSV at '{filepath}' has no rows.")

    kolom_tanggal = _find_column(df, ["Tanggal", "Date"])
    kolom_open = _find_column(df, ["Buka*", "Open"])
    kolom_close = _find_column(df, ["Tutup**", "Close"])

    df[kolom_tanggal] = pd.to_datetime(df[kolom_tanggal], format="mixed", errors="coerce")
    n_bad_dates = int(df[kolom_tanggal].isna().sum())
    if n_bad_dates:
        df = df.dropna(subset=[kolom_tanggal])
        print(f"Peringatan: {n_bad_dates} baris dengan tanggal tak terbaca dibuang dari '{filepath}'.")

    df = df.sort_values(kolom_tanggal).reset_index(drop=True)

    for kolom in (kolom_open, kolom_close):
        df[kolom] = _clean_currency_column(df[kolom])

    # Forward-fill untuk mengatasi data yang hilang secara berurutan
    df_bersih = df[[kolom_open, kolom_close]].ffill().dropna()

    if df_bersih.empty:
        raise DataFormatError(
            f"Tidak ada baris valid tersisa setelah pembersihan di '{filepath}'. "
            f"Periksa format kolom '{kolom_open}'/'{kolom_close}'."
        )

    return df, df_bersih, kolom_tanggal, kolom_close
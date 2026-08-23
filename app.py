import html
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

import streamlit as st
import pandas as pd
import numpy as np
import io
import warnings
import datetime
import os
from mlxtend.frequent_patterns import fpgrowth, association_rules
from sklearn.preprocessing import MultiLabelBinarizer

# Suppress warnings
warnings.filterwarnings("ignore")

# Parse date function
def parse_invoice_date(invoice_str):
    if not isinstance(invoice_str, str):
        return None, None
    # Replace common separators with spaces to tokenize
    clean_str = invoice_str.replace('/', ' ').replace('-', ' ').replace('_', ' ')
    parts = [p.strip() for p in clean_str.split() if p.strip()]
    if not parts:
        return None, None
    
    roman_map = {
        'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7, 'VIII': 8, 'IX': 9, 'X': 10, 'XI': 11, 'XII': 12
    }
    
    month = None
    # Find month (Roman numeral)
    for p in parts:
        p_upper = p.upper()
        if p_upper in roman_map:
            month = roman_map[p_upper]
            break
            
    # Find year (typically 2 digits like 25 -> 2025 or 4 digits like 2025)
    year = None
    # Let's check from the end of parts (from right to left)
    for p in reversed(parts):
        p_upper = p.upper()
        if p_upper in roman_map:
            continue
        if p.isdigit():
            val = int(p)
            if len(p) == 2:
                year = 2000 + val
                break
            elif len(p) == 4 and 1990 <= val <= 2100:
                year = val
                break
                
    # Fallback for year if not found yet (from left to right)
    if year is None:
        for p in parts:
            if p.isdigit():
                val = int(p)
                if len(p) == 2:
                    year = 2000 + val
                elif len(p) == 4 and 1990 <= val <= 2100:
                    year = val
                    
    return month, year

def safe_year_label(x):
    if pd.isna(x):
        return "Lain-lain"
    try:
        val = int(float(x))
        if 1990 <= val <= 2100:
            return str(val)
    except (ValueError, TypeError):
        pass
    return "Lain-lain"

def standardize_columns(df):
    # Strip whitespaces from column names
    cols = {c: str(c).strip() for c in df.columns}
    df = df.rename(columns=cols)
    
    found_invoice = None
    found_item = None
    found_date = None
    
    # 1. Look for exact case-insensitive matches first
    for c in df.columns:
        c_low = c.lower()
        if c_low == 'no invoice':
            found_invoice = c
        elif c_low == 'item':
            found_item = c
        elif c_low in ['tanggal', 'date', 'tgl']:
            found_date = c
            
    # 2. Look for close candidates if not found yet
    invoice_candidates = ['no_invoice', 'no. invoice', 'no.invoice', 'invoice', 'nomor invoice', 'no faktu', 'no. faktu', 'no faktur', 'no. faktur', 'faktur']
    item_candidates = ['produk', 'nama produk', 'nama barang', 'barang', 'items', 'nama_barang', 'nama_produk']
    date_candidates = ['tanggal transaksi', 'tgl transaksi', 'tgl invoice', 'tanggal invoice', 'transaction date', 'inv date']
    
    if not found_invoice:
        for c in df.columns:
            c_low = c.lower()
            if c_low in invoice_candidates:
                found_invoice = c
                break
                
    if not found_item:
        for c in df.columns:
            c_low = c.lower()
            if c_low in item_candidates:
                found_item = c
                break

    if not found_date:
        for c in df.columns:
            c_low = c.lower()
            if c_low in date_candidates:
                found_date = c
                break
                
    # 3. Look for substring matches if still not found
    if not found_invoice:
        for c in df.columns:
            c_low = c.lower()
            if any(cand in c_low for cand in ['invoice', 'faktur']):
                found_invoice = c
                break
                
    if not found_item:
        for c in df.columns:
            c_low = c.lower()
            if any(cand in c_low for cand in ['produk', 'barang', 'item']):
                found_item = c
                break

    if not found_date:
        for c in df.columns:
            c_low = c.lower()
            if any(cand in c_low for cand in ['tanggal', 'tgl', 'date']) and c != found_invoice and c != found_item:
                found_date = c
                break
                
    # 4. Fallback to column indices if still missing
    if not found_invoice and len(df.columns) > 0:
        found_invoice = df.columns[0]
    if not found_item and len(df.columns) > 1:
        if df.columns[1] != found_invoice:
            found_item = df.columns[1]
        elif len(df.columns) > 2:
            found_item = df.columns[2]
            
    rename_dict = {}
    if found_invoice:
        rename_dict[found_invoice] = 'No Invoice'
    if found_item and found_item != found_invoice:
        rename_dict[found_item] = 'Item'
    if found_date and found_date not in [found_invoice, found_item]:
        rename_dict[found_date] = 'Tanggal'
        
    return df.rename(columns=rename_dict)

def extract_row_date(row):
    """Extract standard datetime.date object from row (via Tanggal column or No Invoice)"""
    # 1. Direct Tanggal column check
    if 'Tanggal' in row and pd.notna(row['Tanggal']):
        try:
            val = row['Tanggal']
            if isinstance(val, (datetime.date, datetime.datetime)):
                return val.date() if isinstance(val, datetime.datetime) else val
            ts = pd.to_datetime(val, dayfirst=True, errors='coerce')
            if pd.notna(ts):
                return ts.date()
        except Exception:
            pass

    # 2. Extract from No Invoice
    inv_str = str(row.get('No Invoice', '')).strip()
    if not inv_str or inv_str.upper() == 'NAN':
        return None

    clean_str = inv_str.replace('/', ' ').replace('-', ' ').replace('_', ' ').replace('.', ' ')
    parts = [p.strip() for p in clean_str.split() if p.strip()]
    if not parts:
        return None

    roman_map = {
        'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6,
        'VII': 7, 'VIII': 8, 'IX': 9, 'X': 10, 'XI': 11, 'XII': 12
    }

    month = None
    for p in parts:
        p_upper = p.upper()
        if p_upper in roman_map:
            month = roman_map[p_upper]
            break

    year = None
    for p in reversed(parts):
        p_upper = p.upper()
        if p_upper in roman_map:
            continue
        if p.isdigit():
            val = int(p)
            if len(p) == 2:
                year = 2000 + val
                break
            elif len(p) == 4 and 1990 <= val <= 2100:
                year = val
                break

    if year is None:
        for p in parts:
            if p.isdigit():
                val = int(p)
                if len(p) == 2:
                    year = 2000 + val
                elif len(p) == 4 and 1990 <= val <= 2100:
                    year = val

    day = None
    if month is not None and year is not None:
        for p in parts:
            if p.isdigit():
                val = int(p)
                if val != year and val != (year - 2000) and 1 <= val <= 31 and day is None:
                    day = val
                    break
        try:
            return datetime.date(year, month, day if day else 1)
        except Exception:
            return datetime.date(year, month, 1)

    digits = [int(p) for p in parts if p.isdigit()]
    if year is not None:
        remaining = [d for d in digits if d != year and d != (year - 2000)]
        if len(remaining) >= 2:
            d1, d2 = remaining[0], remaining[1]
            if 1 <= d1 <= 31 and 1 <= d2 <= 12:
                try:
                    return datetime.date(year, d2, d1)
                except Exception:
                    pass
            elif 1 <= d1 <= 12 and 1 <= d2 <= 31:
                try:
                    return datetime.date(year, d1, d2)
                except Exception:
                    pass
        elif len(remaining) == 1:
            d1 = remaining[0]
            if 1 <= d1 <= 12:
                try:
                    return datetime.date(year, d1, 1)
                except Exception:
                    pass

    return None

def run_fpgrowth_algorithm(df_subset, delimiter='+', min_support=0.01, min_confidence=0.30):
    """Run FP-Growth on a subset of data with given delimiter and thresholds"""
    try:
        df_clean = df_subset[['No Invoice', 'Item']].dropna()
        df_clean['No Invoice'] = df_clean['No Invoice'].astype(str).str.strip()
        df_clean['Item'] = df_clean['Item'].astype(str).str.strip().str.upper()
        
        # Check delimiter presence or auto-detect
        if not df_clean['Item'].str.contains(delimiter, regex=False).any():
            auto_d = auto_detect_delimiter(df_clean['Item'])
            if df_clean['Item'].str.contains(auto_d, regex=False).any():
                delimiter = auto_d

        df_clean['Item'] = df_clean['Item'].str.split(delimiter, regex=False)
        df_exploded = df_clean.explode('Item')
        df_exploded['Item'] = df_exploded['Item'].astype(str).str.strip()
        df_exploded = df_exploded[(df_exploded['Item'] != '') & (df_exploded['Item'].str.upper() != 'NAN')]
        df_exploded = df_exploded.drop_duplicates(subset=['No Invoice', 'Item'])
        
        invoice_item_counts = df_exploded.groupby('No Invoice')['Item'].nunique()
        multi_invoices = invoice_item_counts[invoice_item_counts > 1].index
        single_invoices = invoice_item_counts[invoice_item_counts == 1].index
        
        total_uniques = len(invoice_item_counts)
        multi_uniques = len(multi_invoices)
        single_uniques = len(single_invoices)
        
        df_multi = df_exploded[df_exploded['No Invoice'].isin(multi_invoices)].copy()
        total_variations = df_multi['Item'].nunique() if len(df_multi) > 0 else 0
        
        frequent_itemsets = pd.DataFrame()
        rules_df = pd.DataFrame()
        
        if multi_uniques > 0:
            normalized_data = df_multi.groupby('No Invoice')['Item'].apply(list).reset_index()
            mlb = MultiLabelBinarizer()
            encoded = mlb.fit_transform(normalized_data['Item'])
            encoded_df = pd.DataFrame(encoded, columns=mlb.classes_)
            final_data = pd.concat([normalized_data[['No Invoice']], encoded_df], axis=1)
            
            X = final_data.drop(columns=['No Invoice']).astype(bool)
            frequent_itemsets = fpgrowth(X, min_support=min_support, use_colnames=True)
            
            if len(frequent_itemsets) > 0:
                try:
                    raw_rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
                    if len(raw_rules) > 0:
                        for col in ['support', 'confidence', 'lift']:
                            if col in raw_rules.columns:
                                raw_rules[col] = pd.to_numeric(raw_rules[col], errors='coerce')
                        raw_rules = raw_rules.replace([np.inf, -np.inf], np.nan)
                        raw_rules = raw_rules.dropna(subset=['support', 'confidence', 'lift', 'antecedents', 'consequents'])
                        raw_rules = raw_rules[raw_rules['antecedents'].apply(lambda x: len(x) > 0 if isinstance(x, (set, frozenset, list)) else False)]
                        raw_rules = raw_rules[raw_rules['consequents'].apply(lambda x: len(x) > 0 if isinstance(x, (set, frozenset, list)) else False)]
                        
                        rules_df = raw_rules[raw_rules['lift'] > 1].copy()
                        rules_df = rules_df.sort_values(
                            by=['lift', 'confidence', 'support'],
                            ascending=[False, False, False]
                        ).reset_index(drop=True)
                except Exception:
                    rules_df = pd.DataFrame()
        else:
            final_data = pd.DataFrame()
                    
        return {
            'rules_df': rules_df,
            'frequent_itemsets': frequent_itemsets,
            'total_uniques': total_uniques,
            'multi_uniques': multi_uniques,
            'single_uniques': single_uniques,
            'total_variations': total_variations,
            'final_data': final_data if multi_uniques > 0 else pd.DataFrame()
        }
    except Exception:
        return None

def render_delimiter_selector(key_prefix, help_text="Tentukan simbol/karakter yang digunakan untuk memisahkan beberapa produk dalam satu sel invoice."):
    col_sel, col_cust = st.columns([2, 2])
    with col_sel:
        delim_type = st.selectbox(
            "Pilih Karakter Pemisah Item (Delimiter):",
            options=["Plus (+)", "Koma (,)", "Titik Koma (;)", "Titik Tengah (·)", "Kustom (Input Manual)"],
            index=0,
            key=f"{key_prefix}_select",
            help=help_text
        )
    
    selected_delim = "+"
    invalid_delim_error = None
    
    if delim_type == "Plus (+)":
        selected_delim = "+"
    elif delim_type == "Koma (,)":
        selected_delim = ","
    elif delim_type == "Titik Koma (;)":
        selected_delim = ";"
    elif delim_type == "Titik Tengah (·)":
        selected_delim = "·"
    else: # Kustom (Input Manual)
        with col_cust:
            custom_val = st.text_input(
                "Masukkan Karakter Pemisah Kustom:",
                value="",
                placeholder="misal: / atau |",
                key=f"{key_prefix}_custom_input",
                help="Ketik karakter pemisah kustom. Karakter '-' tidak diperbolehkan."
            )
            if custom_val:
                if "-" in custom_val:
                    invalid_delim_error = " Karakter '-' (strip/tanda hubung) tidak diperbolehkan sebagai pemisah transaksi karena sering menjadi bagian dari nama/kode/SKU produk (contoh: BAUT-M8). Harap gunakan simbol pemisah lain (+, ,, ;, ·, /)!"
                else:
                    selected_delim = custom_val
            else:
                invalid_delim_error = " Harap masukkan karakter pemisah kustom (misal: / atau |)."
                
    return selected_delim, invalid_delim_error

def auto_detect_delimiter(series):
    potential_delims = ['+', ',', ';', '·', '/', '|']
    for d in potential_delims:
        if series.astype(str).str.contains(d, regex=False).any():
            return d
    return '+'

def get_or_compute_fpg_results(df_raw):
    if 'fpg_results' in st.session_state and st.session_state.fpg_results is not None:
        return st.session_state.fpg_results
    
    try:
        df_clean = df_raw[['No Invoice', 'Item']].dropna()
        df_clean['No Invoice'] = df_clean['No Invoice'].astype(str).str.strip()
        df_clean['Item'] = df_clean['Item'].astype(str).str.strip().str.upper()
        
        auto_delim = auto_detect_delimiter(df_clean['Item'])
        
        df_clean['Item'] = df_clean['Item'].str.split(auto_delim, regex=False)
        df_exploded = df_clean.explode('Item')
        df_exploded['Item'] = df_exploded['Item'].astype(str).str.strip()
        df_exploded = df_exploded[(df_exploded['Item'] != '') & (df_exploded['Item'].str.upper() != 'NAN')]
        df_exploded = df_exploded.drop_duplicates(subset=['No Invoice', 'Item'])
        
        invoice_counts = df_exploded.groupby('No Invoice')['Item'].nunique()
        multi_invs = invoice_counts[invoice_counts > 1].index
        single_invs = invoice_counts[invoice_counts == 1].index
        
        total_uniques = len(invoice_counts)
        multi_uniques = len(multi_invs)
        single_uniques = len(single_invs)
        
        df_multi = df_exploded[df_exploded['No Invoice'].isin(multi_invs)].copy()
        total_variations = df_multi['Item'].nunique() if len(df_multi) > 0 else 0
        
        rules_df = pd.DataFrame()
        frequent_itemsets = pd.DataFrame()
        
        if multi_uniques > 0:
            normalized_data = df_multi.groupby('No Invoice')['Item'].apply(list).reset_index()
            mlb = MultiLabelBinarizer()
            encoded = mlb.fit_transform(normalized_data['Item'])
            encoded_df = pd.DataFrame(encoded, columns=mlb.classes_)
            final_data = pd.concat([normalized_data[['No Invoice']], encoded_df], axis=1)
            
            X = final_data.drop(columns=['No Invoice']).astype(bool)
            frequent_itemsets = fpgrowth(X, min_support=0.01, use_colnames=True)
            
            if len(frequent_itemsets) > 0:
                raw_rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.1)
                if len(raw_rules) > 0:
                    for col in ['support', 'confidence', 'lift']:
                        if col in raw_rules.columns:
                            raw_rules[col] = pd.to_numeric(raw_rules[col], errors='coerce')
                    raw_rules = raw_rules.replace([np.inf, -np.inf], np.nan).dropna(subset=['support', 'confidence', 'lift', 'antecedents', 'consequents'])
                    raw_rules = raw_rules[raw_rules['antecedents'].apply(lambda x: len(x) > 0 if isinstance(x, (set, frozenset, list)) else False)]
                    raw_rules = raw_rules[raw_rules['consequents'].apply(lambda x: len(x) > 0 if isinstance(x, (set, frozenset)) else False)]
                    
                    rules_df = raw_rules[raw_rules['lift'] > 1].sort_values(
                        by=['lift', 'confidence', 'support'],
                        ascending=[False, False, False]
                    ).reset_index(drop=True)
                    
        res = {
            'rules_df': rules_df,
            'frequent_itemsets': frequent_itemsets,
            'total_uniques': total_uniques,
            'multi_uniques': multi_uniques,
            'single_uniques': single_uniques,
            'total_variations': total_variations,
            'period': "Semua Periode"
        }
        st.session_state.fpg_results = res
        return res
    except Exception:
        return None

# Generate report PDF function
def generate_report_pdf(df_raw, total_uniques, single_uniques, multi_uniques, rules_df, frequent_itemsets, min_support, min_confidence, total_variations=0, selected_period="Semua Bulan"):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )
    
    styles = getSampleStyleSheet()
    
    style_company = ParagraphStyle(
        'CompanyTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#1E3A8A'),
        alignment=TA_CENTER
    )
    style_subtitle = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#2563EB'),
        alignment=TA_CENTER
    )
    style_meta = ParagraphStyle(
        'MetaText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#475569'),
        alignment=TA_CENTER
    )
    style_sec_heading = ParagraphStyle(
        'SecHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#0F172A'),
        spaceBefore=12,
        spaceAfter=6
    )
    style_body = ParagraphStyle(
        'BodyTextCustom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#334155')
    )
    style_body_bold = ParagraphStyle(
        'BodyBoldCustom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#0F172A')
    )
    style_table_header = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.white,
        alignment=TA_CENTER
    )
    style_table_cell = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor('#1E293B')
    )
    style_table_cell_center = ParagraphStyle(
        'TableCellCenter',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor('#1E293B'),
        alignment=TA_CENTER
    )
    
    elements = []
    current_time = datetime.datetime.now().strftime("%d-%m-%Y %H:%M:%S")
    
    header_data = [
        [Paragraph("PT RESTU DORO MANDIRI", style_company)],
        [Paragraph("LAPORAN ANALISIS POLA TRANSAKSI PENJUALAN (FP-GROWTH)", style_subtitle)],
        [Paragraph(f"<b>Dibuat Pada:</b> {current_time} &nbsp;&nbsp;|&nbsp;&nbsp; <b>Periode Analisis:</b> {html.escape(str(selected_period))}", style_meta)],
        [Paragraph(f"<b>Parameter Model:</b> Minimum Support = {min_support:.3f} ({min_support*100:.1f}%) &nbsp;|&nbsp; Minimum Confidence = {min_confidence:.2f} ({min_confidence*100:.0f}%)", style_meta)]
    ]
    header_table = Table(header_data, colWidths=[520])
    header_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#EFF6FF')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#BFDBFE')),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
    ]))
    elements.append(header_table)
    elements.append(Spacer(1, 12))
    
    elements.append(Paragraph("A. RINGKASAN DATASET & TRANSAKSI", style_sec_heading))
    
    pct_multi = (multi_uniques / total_uniques * 100) if total_uniques > 0 else 0.0
    summary_data = [
        [Paragraph("<b>Metrik Transaksi</b>", style_table_header), Paragraph("<b>Nilai / Jumlah</b>", style_table_header)],
        [Paragraph("Total Transaksi Unik (Invoice)", style_table_cell), Paragraph(f"<b>{total_uniques:,}</b>", style_table_cell_center)],
        [Paragraph("Transaksi Single Item", style_table_cell), Paragraph(f"<b>{single_uniques:,}</b>", style_table_cell_center)],
        [Paragraph("Transaksi Multiproduk", style_table_cell), Paragraph(f"<b>{multi_uniques:,}</b>", style_table_cell_center)],
        [Paragraph("Variasi Jenis Produk Unik", style_table_cell), Paragraph(f"<b>{total_variations:,}</b>", style_table_cell_center)],
    ]
    sum_table = Table(summary_data, colWidths=[340, 180])
    sum_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (1,0), colors.HexColor('#2563EB')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
    ]))
    elements.append(sum_table)
    elements.append(Spacer(1, 12))
    
    elements.append(Paragraph("B. FREKUENSI & SUPPORT PRODUK (PRODUK TERLARIS)", style_sec_heading))
    
    if frequent_itemsets is not None and len(frequent_itemsets) > 0:
        single_items = frequent_itemsets[frequent_itemsets['itemsets'].apply(lambda x: len(x) == 1)].copy()
        if len(single_items) > 0:
            single_items['Item'] = single_items['itemsets'].apply(lambda x: list(x)[0])
            single_items = single_items.sort_values(by='support', ascending=False).head(15)
            
            s_data = [[Paragraph("<b>Nama Produk Tunggal</b>", style_table_header), Paragraph("<b>Total Transaksi</b>", style_table_header), Paragraph("<b>Support (%)</b>", style_table_header)]]
            for _, r in single_items.iterrows():
                item_name = html.escape(str(r['Item']))
                tx_count = int(round(r['support'] * multi_uniques))
                supp_pct = r['support'] * 100
                s_data.append([
                    Paragraph(item_name, style_table_cell),
                    Paragraph(f"{tx_count:,} kali", style_table_cell_center),
                    Paragraph(f"{supp_pct:.2f}%", style_table_cell_center)
                ])
            
            elements.append(Paragraph("<b>[ Produk Tunggal Terlaris (Sering Dibeli) ]</b>", style_body_bold))
            elements.append(Spacer(1, 4))
            s_table = Table(s_data, colWidths=[280, 120, 120])
            s_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#10B981')),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
                ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F0FDF4')]),
                ('TOPPADDING', (0,0), (-1,-1), 4),
                ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ]))
            elements.append(s_table)
            elements.append(Spacer(1, 10))
            
        combo_items = frequent_itemsets[frequent_itemsets['itemsets'].apply(lambda x: len(x) > 1)].copy()
        if len(combo_items) > 0:
            combo_items['Kombinasi'] = combo_items['itemsets'].apply(lambda x: " + ".join(sorted(list(x))))
            combo_items = combo_items.sort_values(by='support', ascending=False).head(15)
            
            c_data = [[Paragraph("<b>Kombinasi Produk</b>", style_table_header), Paragraph("<b>Dibeli Bersama</b>", style_table_header), Paragraph("<b>Support (%)</b>", style_table_header)]]
            for _, r in combo_items.iterrows():
                combo_name = html.escape(str(r['Kombinasi']))
                tx_count = int(round(r['support'] * multi_uniques))
                supp_pct = r['support'] * 100
                c_data.append([
                    Paragraph(combo_name, style_table_cell),
                    Paragraph(f"{tx_count:,} kali", style_table_cell_center),
                    Paragraph(f"{supp_pct:.2f}%", style_table_cell_center)
                ])
                
            elements.append(Paragraph("<b>[ Kombinasi Produk Terlaris (Sering Dibeli Bersama) ]</b>", style_body_bold))
            elements.append(Spacer(1, 4))
            c_table = Table(c_data, colWidths=[280, 120, 120])
            c_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#3B82F6')),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
                ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#EFF6FF')]),
                ('TOPPADDING', (0,0), (-1,-1), 4),
                ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ]))
            elements.append(c_table)
            elements.append(Spacer(1, 12))
    else:
        elements.append(Paragraph("Tidak ada kombinasi produk yang memenuhi kriteria minimum support.", style_body))
        elements.append(Spacer(1, 12))

    elements.append(Paragraph("C. ATURAN ASOSIASI PENJUALAN (PRODUK SIGNIFIKAN)", style_sec_heading))
    if rules_df is not None and len(rules_df) > 0:
        sorted_rules = rules_df.sort_values(by=['lift', 'confidence', 'support'], ascending=[False, False, False]).reset_index(drop=True)
        
        r_data = [[
            Paragraph("<b>Jika Membeli (Antecedent)</b>", style_table_header),
            Paragraph("<b>Maka Membeli (Consequent)</b>", style_table_header),
            Paragraph("<b>Support</b>", style_table_header),
            Paragraph("<b>Confidence</b>", style_table_header),
            Paragraph("<b>Lift</b>", style_table_header)
        ]]
        
        for _, r in sorted_rules.iterrows():
            ant = ", ".join(sorted(list(r['antecedents']))) if isinstance(r['antecedents'], (set, frozenset, list)) else str(r['antecedents'])
            con = ", ".join(sorted(list(r['consequents']))) if isinstance(r['consequents'], (set, frozenset, list)) else str(r['consequents'])
            r_data.append([
                Paragraph(html.escape(ant), style_table_cell),
                Paragraph(html.escape(con), style_table_cell),
                Paragraph(f"{r['support']*100:.2f}%", style_table_cell_center),
                Paragraph(f"{r['confidence']*100:.2f}%", style_table_cell_center),
                Paragraph(f"{r['lift']:.3f}", style_table_cell_center)
            ])
            
        r_table = Table(r_data, colWidths=[165, 165, 60, 65, 65])
        r_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1E3A8A')),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F8FAFC')]),
            ('TOPPADDING', (0,0), (-1,-1), 4),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ]))
        elements.append(r_table)
        elements.append(Spacer(1, 12))
        
        elements.append(Paragraph("D. REKOMENDASI KERJA TIM OPERASIONAL & JADWAL PRODUKSI", style_sec_heading))
        
        for idx, r in sorted_rules.iterrows():
            ant = ", ".join(sorted(list(r['antecedents']))) if isinstance(r['antecedents'], (set, frozenset, list)) else str(r['antecedents'])
            con = ", ".join(sorted(list(r['consequents']))) if isinstance(r['consequents'], (set, frozenset, list)) else str(r['consequents'])
            conf_pct = r['confidence'] * 100
            conf_raw = r['confidence']
            lift_val = r['lift']
            sup_pct = r['support'] * 100
            
            if lift_val >= 10 and (conf_raw >= 0.80 or conf_pct >= 80):
                prio_text = "PRIORITAS UTAMA (SANGAT TINGGI)"
                bg_color = colors.HexColor('#FEF2F2')
                border_color = colors.HexColor('#DC2626')
            elif lift_val >= 5 and (conf_raw >= 0.60 or conf_pct >= 60):
                prio_text = "PRIORITAS SEDANG"
                bg_color = colors.HexColor('#FFFBEB')
                border_color = colors.HexColor('#D97706')
            else:
                prio_text = "PRIORITAS STANDAR"
                bg_color = colors.HexColor('#EFF6FF')
                border_color = colors.HexColor('#2563EB')
                
            rec_content = [
                [Paragraph(f"<b>REKOMENDASI PRODUKSI #{idx+1}</b> &nbsp;&nbsp;|&nbsp;&nbsp; <font color='{border_color.hexval()}'><b>{prio_text}</b></font>", style_body_bold)],
                [Paragraph(f"Apabila memproduksi/menyiapkan <b>[ {html.escape(ant)} ]</b>, disarankan juga memproduksi/menyiapkan <b>[ {html.escape(con)} ]</b>.", style_body)],
                [Paragraph(f"<b>Kemungkinan Muncul Bersama (Confidence):</b> {conf_pct:.2f}% &nbsp;|&nbsp; <b>Frekuensi Kemunculan Bersama (Support):</b> {sup_pct:.2f}% &nbsp;|&nbsp; <b>Kekuatan Hubungan (Lift):</b> {lift_val:.3f}", style_meta)]
            ]
            rec_table = Table(rec_content, colWidths=[510])
            rec_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), bg_color),
                ('BOX', (0,0), (-1,-1), 1, border_color),
                ('TOPPADDING', (0,0), (-1,-1), 4),
                ('BOTTOMPADDING', (0,0), (-1,-1), 4),
                ('LEFTPADDING', (0,0), (-1,-1), 8),
                ('RIGHTPADDING', (0,0), (-1,-1), 8),
            ]))
            
            elements.append(KeepTogether([rec_table, Spacer(1, 6)]))
    else:
        elements.append(Paragraph("Tidak ditemukan hubungan asosiasi produk yang memenuhi ambang batas parameter.", style_body))

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()

# Generate dashboard report PDF function
def generate_dashboard_report_pdf(df_dash, df_dash_items, selected_period, fpg_results=None):
    """
    Generate PDF Laporan Tren & Analisis Penjualan Bulanan.
    Penambahan Ringkasan FP-Growth hanya menggunakan hasil model yang
    sudah tersedia, sehingga tidak mengubah algoritma, parameter, atau
    hasil pemodelan.
    """
    # Gunakan hasil FP-Growth yang sudah dihitung.
    # Tidak menjalankan ulang FP-Growth di dalam fungsi laporan.
    if fpg_results is None:
        fpg_results = st.session_state.get('fpg_results')

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()
    style_company = ParagraphStyle(
        'DashCompany', parent=styles['Heading1'], fontName='Helvetica-Bold',
        fontSize=18, leading=22, textColor=colors.HexColor('#1E3A8A'),
        alignment=TA_CENTER
    )
    style_subtitle = ParagraphStyle(
        'DashSubtitle', parent=styles['Normal'], fontName='Helvetica-Bold',
        fontSize=12, leading=16, textColor=colors.HexColor('#2563EB'),
        alignment=TA_CENTER
    )
    style_meta = ParagraphStyle(
        'DashMeta', parent=styles['Normal'], fontName='Helvetica',
        fontSize=9, leading=13, textColor=colors.HexColor('#475569'),
        alignment=TA_CENTER
    )
    style_heading = ParagraphStyle(
        'DashHeading', parent=styles['Heading2'], fontName='Helvetica-Bold',
        fontSize=12, leading=16, textColor=colors.HexColor('#0F172A'),
        spaceBefore=12, spaceAfter=6
    )
    style_body = ParagraphStyle(
        'DashBody', parent=styles['Normal'], fontName='Helvetica',
        fontSize=9, leading=13, textColor=colors.HexColor('#334155')
    )
    style_header = ParagraphStyle(
        'DashHeader', parent=styles['Normal'], fontName='Helvetica-Bold',
        fontSize=8.5, leading=11, textColor=colors.white,
        alignment=TA_CENTER
    )
    style_cell = ParagraphStyle(
        'DashCell', parent=styles['Normal'], fontName='Helvetica',
        fontSize=8, leading=11, textColor=colors.HexColor('#1E293B')
    )
    style_center = ParagraphStyle(
        'DashCenter', parent=styles['Normal'], fontName='Helvetica',
        fontSize=8, leading=11, textColor=colors.HexColor('#1E293B'),
        alignment=TA_CENTER
    )
    style_small = ParagraphStyle(
        'DashSmall', parent=styles['Normal'], fontName='Helvetica',
        fontSize=7.5, leading=10, textColor=colors.HexColor('#64748B')
    )

    elements = []
    current_time = datetime.datetime.now().strftime('%d-%m-%Y %H:%M:%S')
    total_inv = df_dash['No Invoice'].nunique() if df_dash is not None and 'No Invoice' in df_dash.columns else 0
    total_qty = len(df_dash_items) if df_dash_items is not None else 0
    total_variations = (
        df_dash_items['Item_List'].nunique()
        if df_dash_items is not None and 'Item_List' in df_dash_items.columns else 0
    )

    header = Table([
        [Paragraph('PT RESTU DORO MANDIRI', style_company)],
        [Paragraph('LAPORAN TREN & ANALISIS PENJUALAN BULANAN', style_subtitle)],
        [Paragraph(
            f'<b>Dibuat Pada:</b> {current_time} &nbsp;&nbsp;|&nbsp;&nbsp; '
            f'<b>Periode Laporan:</b> {html.escape(str(selected_period))}',
            style_meta
        )]
    ], colWidths=[520])
    header.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#EFF6FF')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#BFDBFE')),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('ALIGN', (0,0), (-1,-1), 'CENTER')
    ]))
    elements += [header, Spacer(1, 12)]

    # =========================================================
    # 1. RINGKASAN KINERJA PENJUALAN
    # =========================================================
    elements.append(Paragraph('1. RINGKASAN KINERJA PENJUALAN', style_heading))
    summary = [
        [Paragraph('<b>Metrik Penjualan</b>', style_header),
         Paragraph('<b>Nilai / Kuantitas</b>', style_header)],
        [Paragraph('Jumlah Transaksi (Invoice Unik)', style_cell),
         Paragraph(f'<b>{total_inv:,}</b>', style_center)],
        [Paragraph('Total Kuantitas Item Terjual', style_cell),
         Paragraph(f'<b>{total_qty:,} unit</b>', style_center)],
        [Paragraph('Variasi Jenis Produk Unik', style_cell),
         Paragraph(f'<b>{total_variations:,} jenis</b>', style_center)]
    ]
    stbl = Table(summary, colWidths=[340,180])
    stbl.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#8B5CF6')),
        ('GRID',(0,0),(-1,-1),0.5,colors.HexColor('#E2E8F0')),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F8FAFC')]),
        ('TOPPADDING',(0,0),(-1,-1),5),
        ('BOTTOMPADDING',(0,0),(-1,-1),5)
    ]))
    elements += [stbl, Spacer(1, 6)]
    elements.append(Paragraph(
        f'Pada periode <b>{html.escape(str(selected_period))}</b>, PT Restu Doro Mandiri '
        f'mencatatkan <b>{total_inv:,} transaksi unik (invoice)</b> dengan total volume '
        f'produk sebanyak <b>{total_qty:,} unit item</b> dan <b>{total_variations:,} '
        f'jenis produk unik</b>.',
        style_body
    ))

    # =========================================================
    # 2. TREN JUMLAH TRANSAKSI PER BULAN
    # =========================================================
    elements.append(Paragraph('2. TREN JUMLAH TRANSAKSI PER BULAN', style_heading))
    if df_dash is not None and not df_dash.empty and {
        'Periode','Bulan_Num','Tahun','No Invoice'
    }.issubset(df_dash.columns):
        valid = df_dash[
            (df_dash['Periode'] != 'Tidak Terdeteksi') &
            df_dash['Bulan_Num'].notna() &
            df_dash['Tahun'].notna()
        ]
        trend = (
            valid.groupby(['Tahun','Bulan_Num','Periode'])['No Invoice']
            .nunique().reset_index()
            .sort_values(['Tahun','Bulan_Num'])
        )
    else:
        trend = pd.DataFrame()

    if not trend.empty:
        tr_data = [[
            Paragraph('<b>No.</b>', style_header),
            Paragraph('<b>Periode</b>', style_header),
            Paragraph('<b>Jumlah Transaksi</b>', style_header)
        ]]
        for idx, row in trend.reset_index(drop=True).iterrows():
            tr_data.append([
                Paragraph(str(idx+1), style_center),
                Paragraph(html.escape(str(row['Periode'])), style_cell),
                Paragraph(f"{int(row['No Invoice']):,} transaksi", style_center)
            ])
        trtbl = Table(tr_data, colWidths=[45,295,180])
        trtbl.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#2563EB')),
            ('GRID',(0,0),(-1,-1),0.5,colors.HexColor('#E2E8F0')),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#EFF6FF')]),
            ('TOPPADDING',(0,0),(-1,-1),4),
            ('BOTTOMPADDING',(0,0),(-1,-1),4)
        ]))
        elements += [trtbl, Spacer(1,8)]

        mean_tx = trend['No Invoice'].mean()
        max_row = trend.loc[trend['No Invoice'].idxmax()]
        min_row = trend.loc[trend['No Invoice'].idxmin()]
        elements.append(Paragraph(
            f'<b>Kesimpulan Analisis Tren Bulanan:</b> Aktivitas transaksi bergerak '
            f'dinamis dengan rata-rata <b>{mean_tx:.1f} pesanan per bulan</b>. '
            f'Tingkat pesanan tertinggi dicapai pada <b>{html.escape(str(max_row["Periode"]))}</b> '
            f'sebanyak <b>{int(max_row["No Invoice"]):,} transaksi</b>, sedangkan volume '
            f'terendah tercatat pada <b>{html.escape(str(min_row["Periode"]))}</b> sebanyak '
            f'<b>{int(min_row["No Invoice"]):,} transaksi</b>.',
            style_body
        ))
    else:
        elements.append(Paragraph(
            'Data waktu tidak terdeteksi dari format nomor invoice.', style_body
        ))

    # =========================================================
    # 3. PRODUK TERLARIS
    # =========================================================
    elements.append(
        Paragraph(
            f'3. PRODUK TERLARIS ({html.escape(str(selected_period))})',
            style_heading
        )
    )
    if df_dash_items is not None and not df_dash_items.empty and 'Item_List' in df_dash_items.columns:
        top_items = df_dash_items['Item_List'].value_counts().head(10).reset_index()
        top_items.columns = ['Nama Produk','Jumlah Terjual']

        prod_data = [[
            Paragraph('<b>No.</b>', style_header),
            Paragraph('<b>Nama Produk</b>', style_header),
            Paragraph('<b>Jumlah Terjual</b>', style_header)
        ]]
        for idx, row in top_items.iterrows():
            prod_data.append([
                Paragraph(str(idx+1), style_center),
                Paragraph(html.escape(str(row['Nama Produk'])), style_cell),
                Paragraph(f"{int(row['Jumlah Terjual']):,} kali", style_center)
            ])

        ptbl = Table(prod_data, colWidths=[45,335,140])
        ptbl.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#10B981')),
            ('GRID',(0,0),(-1,-1),0.5,colors.HexColor('#E2E8F0')),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#ECFDF5')]),
            ('TOPPADDING',(0,0),(-1,-1),4),
            ('BOTTOMPADDING',(0,0),(-1,-1),4)
        ]))
        elements += [ptbl, Spacer(1,8)]

        best = top_items.iloc[0]
        second = top_items.iloc[1] if len(top_items) > 1 else None
        second_text = (
            f", disusul oleh <b>{html.escape(str(second['Nama Produk']))}</b> "
            f"sebanyak <b>{int(second['Jumlah Terjual']):,} kali transaksi</b>"
            if second is not None else ''
        )
        elements.append(Paragraph(
            f'<b>Kesimpulan Analisis Produk Terlaris:</b> Komponen produk '
            f'<b>{html.escape(str(best["Nama Produk"]))}</b> mendominasi penjualan pada '
            f'periode <b>{html.escape(str(selected_period))}</b> dengan total '
            f'<b>{int(best["Jumlah Terjual"]):,} kali transaksi</b>{second_text}.',
            style_body
        ))
    else:
        elements.append(Paragraph('Tidak ada data produk terlaris.', style_body))

    # =========================================================
    # 4. SELURUH VARIASI PRODUK TERLARIS
    # =========================================================
    elements.append(
        Paragraph(
            f'4. SELURUH VARIASI PRODUK TERLARIS ({html.escape(str(selected_period))})',
            style_heading
        )
    )
    if df_dash_items is not None and not df_dash_items.empty and 'Item_List' in df_dash_items.columns:
        all_items = df_dash_items['Item_List'].value_counts().reset_index()
        all_items.columns = ['Nama Produk','Jumlah Terjual']
        all_items['Support (%)'] = (
            all_items['Jumlah Terjual'] / total_inv * 100
            if total_inv > 0 else 0.0
        )

        all_data = [[
            Paragraph('<b>No.</b>', style_header),
            Paragraph('<b>Nama Produk</b>', style_header),
            Paragraph('<b>Jumlah Terjual</b>', style_header),
            Paragraph('<b>Support (%)</b>', style_header)
        ]]
        for idx, row in all_items.iterrows():
            all_data.append([
                Paragraph(str(idx+1), style_center),
                Paragraph(html.escape(str(row['Nama Produk'])), style_cell),
                Paragraph(f"{int(row['Jumlah Terjual']):,}", style_center),
                Paragraph(f"{row['Support (%)']:.2f}%", style_center)
            ])

        atbl = Table(all_data, colWidths=[40,300,90,90], repeatRows=1)
        atbl.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#10B981')),
            ('GRID',(0,0),(-1,-1),0.5,colors.HexColor('#E2E8F0')),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#ECFDF5')]),
            ('TOPPADDING',(0,0),(-1,-1),4),
            ('BOTTOMPADDING',(0,0),(-1,-1),4)
        ]))
        elements.append(atbl)
    else:
        elements.append(Paragraph('Tidak ada data variasi produk.', style_body))

    # =========================================================
    # 5. RINGKASAN FP-GROWTH
    # =========================================================
    elements.append(Paragraph('5. RINGKASAN HASIL FP-GROWTH', style_heading))

    fpg_valid = (
        isinstance(fpg_results, dict)
        and isinstance(fpg_results.get('rules_df'), pd.DataFrame)
        and isinstance(fpg_results.get('frequent_itemsets'), pd.DataFrame)
    )

    if fpg_valid:
        rules = fpg_results.get('rules_df', pd.DataFrame()).copy()
        frequent_itemsets = fpg_results.get('frequent_itemsets', pd.DataFrame()).copy()
        fpg_total = int(fpg_results.get('total_uniques', 0) or 0)
        fpg_multi = int(fpg_results.get('multi_uniques', 0) or 0)
        fpg_single = int(fpg_results.get('single_uniques', 0) or 0)
        fpg_variations = int(fpg_results.get('total_variations', 0) or 0)

        combo_itemsets = (
            frequent_itemsets[
                frequent_itemsets['itemsets'].apply(
                    lambda x: isinstance(x, (set, frozenset, list, tuple)) and len(x) > 1
                )
            ].copy()
            if not frequent_itemsets.empty and 'itemsets' in frequent_itemsets.columns
            else pd.DataFrame()
        )
        single_itemsets = (
            frequent_itemsets[
                frequent_itemsets['itemsets'].apply(
                    lambda x: isinstance(x, (set, frozenset, list, tuple)) and len(x) == 1
                )
            ].copy()
            if not frequent_itemsets.empty and 'itemsets' in frequent_itemsets.columns
            else pd.DataFrame()
        )

        # Ringkasan KPI FP-Growth
        fpg_summary = [
            [Paragraph('<b>Metrik FP-Growth</b>', style_header),
             Paragraph('<b>Hasil</b>', style_header)],
            [Paragraph('Total Transaksi Unik', style_cell),
             Paragraph(f'<b>{fpg_total:,}</b>', style_center)],
            [Paragraph('Transaksi Multiproduk yang Dianalisis', style_cell),
             Paragraph(f'<b>{fpg_multi:,}</b>', style_center)],
            [Paragraph('Transaksi Single Item', style_cell),
             Paragraph(f'<b>{fpg_single:,}</b>', style_center)],
            [Paragraph('Variasi Produk pada Transaksi Multiproduk', style_cell),
             Paragraph(f'<b>{fpg_variations:,}</b>', style_center)],
            [Paragraph('Frequent Itemset', style_cell),
             Paragraph(f'<b>{len(frequent_itemsets):,}</b>', style_center)],
            [Paragraph('Kombinasi Produk (Itemset > 1)', style_cell),
             Paragraph(f'<b>{len(combo_itemsets):,}</b>', style_center)],
            [Paragraph('Aturan Asosiasi / Produk Signifikan (Lift > 1)', style_cell),
             Paragraph(f'<b>{len(rules):,}</b>', style_center)]
        ]
        fpg_tbl = Table(fpg_summary, colWidths=[340,180])
        fpg_tbl.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#2563EB')),
            ('GRID',(0,0),(-1,-1),0.5,colors.HexColor('#E2E8F0')),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#EFF6FF')]),
            ('TOPPADDING',(0,0),(-1,-1),5),
            ('BOTTOMPADDING',(0,0),(-1,-1),5)
        ]))
        elements += [fpg_tbl, Spacer(1,8)]

        elements.append(Paragraph(
            'Ringkasan FP-Growth pada laporan ini menggunakan hasil pemodelan yang '
            'sudah tersedia pada aplikasi. Dengan demikian, penambahan bagian laporan '
            'ini tidak menjalankan ulang maupun mengubah model FP-Growth.',
            style_small
        ))
        elements.append(Spacer(1, 8))

        # ---------------------------------------------------------
        # 5.1 PRODUK SIGNIFIKAN
        # ---------------------------------------------------------
        elements.append(Paragraph('5.1 PRODUK SIGNIFIKAN', style_heading))
        if not rules.empty:
            sorted_rules = rules.sort_values(
                by=['lift','confidence','support'],
                ascending=[False,False,False]
            ).reset_index(drop=True)

            best_rule = sorted_rules.iloc[0]
            ant_best = (
                ", ".join(sorted(list(best_rule['antecedents'])))
                if isinstance(best_rule['antecedents'], (set, frozenset, list, tuple))
                else str(best_rule['antecedents'])
            )
            con_best = (
                ", ".join(sorted(list(best_rule['consequents'])))
                if isinstance(best_rule['consequents'], (set, frozenset, list, tuple))
                else str(best_rule['consequents'])
            )

            elements.append(Paragraph(
                f'Berdasarkan hasil analisis FP-Growth, ditemukan <b>{len(sorted_rules):,} '
                f'aturan asosiasi dengan Lift &gt; 1</b>. Hubungan terkuat menunjukkan '
                f'bahwa transaksi yang memuat <b>{html.escape(ant_best)}</b> juga '
                f'memuat <b>{html.escape(con_best)}</b>, dengan Confidence '
                f'<b>{best_rule["confidence"]*100:.2f}%</b>, Support '
                f'<b>{best_rule["support"]*100:.2f}%</b>, dan Lift '
                f'<b>{best_rule["lift"]:.3f}</b>.',
                style_body
            ))
            elements.append(Spacer(1, 6))

            # Tampilkan 15 aturan signifikan teratas agar PDF tetap terbaca.
            disp_rules = sorted_rules.head(15)
            r_data = [[
                Paragraph('<b>No.</b>', style_header),
                Paragraph('<b>Jika Membeli</b>', style_header),
                Paragraph('<b>Maka Membeli</b>', style_header),
                Paragraph('<b>Support</b>', style_header),
                Paragraph('<b>Confidence</b>', style_header),
                Paragraph('<b>Lift</b>', style_header)
            ]]
            for idx, r in disp_rules.iterrows():
                ant = (
                    ", ".join(sorted(list(r['antecedents'])))
                    if isinstance(r['antecedents'], (set, frozenset, list, tuple))
                    else str(r['antecedents'])
                )
                con = (
                    ", ".join(sorted(list(r['consequents'])))
                    if isinstance(r['consequents'], (set, frozenset, list, tuple))
                    else str(r['consequents'])
                )
                r_data.append([
                    Paragraph(str(idx+1), style_center),
                    Paragraph(html.escape(ant), style_cell),
                    Paragraph(html.escape(con), style_cell),
                    Paragraph(f'{r["support"]*100:.2f}%', style_center),
                    Paragraph(f'{r["confidence"]*100:.2f}%', style_center),
                    Paragraph(f'{r["lift"]:.3f}', style_center)
                ])

            rtbl = Table(r_data, colWidths=[30,145,145,60,70,70], repeatRows=1)
            rtbl.setStyle(TableStyle([
                ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#1E3A8A')),
                ('GRID',(0,0),(-1,-1),0.5,colors.HexColor('#CBD5E1')),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F8FAFC')]),
                ('TOPPADDING',(0,0),(-1,-1),4),
                ('BOTTOMPADDING',(0,0),(-1,-1),4)
            ]))
            elements.append(rtbl)
            if len(sorted_rules) > 15:
                elements.append(Spacer(1,4))
                elements.append(Paragraph(
                    f'Ditampilkan 15 aturan teratas dari total {len(sorted_rules):,} aturan '
                    f'berdasarkan urutan Lift, Confidence, dan Support.',
                    style_small
                ))
        else:
            elements.append(Paragraph(
                'Tidak ditemukan aturan asosiasi yang memenuhi kriteria pada hasil FP-Growth.',
                style_body
            ))

        # ---------------------------------------------------------
        # 5.2 FREKUENSI POLA DAN KOMBINASI TERLARIS
        # ---------------------------------------------------------
        elements.append(Paragraph(
            '5.2 FREKUENSI POLA DAN KOMBINASI TERLARIS', style_heading
        ))

        if not single_itemsets.empty:
            single_itemsets['Item'] = single_itemsets['itemsets'].apply(
                lambda x: list(x)[0] if isinstance(x, (set, frozenset, list, tuple)) else str(x)
            )
            single_itemsets = single_itemsets.sort_values(
                by='support', ascending=False
            ).head(10)

            s_data = [[
                Paragraph('<b>No.</b>', style_header),
                Paragraph('<b>Produk</b>', style_header),
                Paragraph('<b>Frekuensi Transaksi</b>', style_header),
                Paragraph('<b>Support</b>', style_header)
            ]]
            for idx, r in single_itemsets.iterrows():
                tx_count = int(round(float(r['support']) * fpg_multi)) if fpg_multi > 0 else 0
                s_data.append([
                    Paragraph(str(idx+1), style_center),
                    Paragraph(html.escape(str(r['Item'])), style_cell),
                    Paragraph(f'{tx_count:,} kali', style_center),
                    Paragraph(f'{float(r["support"])*100:.2f}%', style_center)
                ])

            stbl2 = Table(s_data, colWidths=[35,285,110,90], repeatRows=1)
            stbl2.setStyle(TableStyle([
                ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#10B981')),
                ('GRID',(0,0),(-1,-1),0.5,colors.HexColor('#E2E8F0')),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#ECFDF5')]),
                ('TOPPADDING',(0,0),(-1,-1),4),
                ('BOTTOMPADDING',(0,0),(-1,-1),4)
            ]))
            elements.append(Paragraph('<b>Frekuensi Produk Terlaris</b>', style_body))
            elements.append(stbl2)
            elements.append(Spacer(1,8))

        if not combo_itemsets.empty:
            combo_itemsets['Kombinasi'] = combo_itemsets['itemsets'].apply(
                lambda x: " + ".join(sorted(list(x)))
                if isinstance(x, (set, frozenset, list, tuple)) else str(x)
            )
            combo_itemsets = combo_itemsets.sort_values(
                by='support', ascending=False
            ).head(10)

            c_data = [[
                Paragraph('<b>No.</b>', style_header),
                Paragraph('<b>Kombinasi Produk</b>', style_header),
                Paragraph('<b>Frekuensi Bersama</b>', style_header),
                Paragraph('<b>Support</b>', style_header)
            ]]
            for idx, r in combo_itemsets.iterrows():
                tx_count = int(round(float(r['support']) * fpg_multi)) if fpg_multi > 0 else 0
                c_data.append([
                    Paragraph(str(idx+1), style_center),
                    Paragraph(html.escape(str(r['Kombinasi'])), style_cell),
                    Paragraph(f'{tx_count:,} kali', style_center),
                    Paragraph(f'{float(r["support"])*100:.2f}%', style_center)
                ])

            ctbl = Table(c_data, colWidths=[35,285,110,90], repeatRows=1)
            ctbl.setStyle(TableStyle([
                ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#3B82F6')),
                ('GRID',(0,0),(-1,-1),0.5,colors.HexColor('#E2E8F0')),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#EFF6FF')]),
                ('TOPPADDING',(0,0),(-1,-1),4),
                ('BOTTOMPADDING',(0,0),(-1,-1),4)
            ]))
            elements.append(Paragraph('<b>Kombinasi Produk Terlaris</b>', style_body))
            elements.append(ctbl)
        elif single_itemsets.empty:
            elements.append(Paragraph(
                'Tidak terdapat frequent itemset yang dapat ditampilkan.', style_body
            ))

        # ---------------------------------------------------------
        # 5.3 REKOMENDASI PERENCANAAN PRODUKSI
        # ---------------------------------------------------------
        elements.append(Paragraph(
            '5.3 REKOMENDASI PERENCANAAN PRODUKSI', style_heading
        ))
        if not rules.empty:
            sorted_rules = rules.sort_values(
                by=['lift','confidence','support'],
                ascending=[False,False,False]
            ).reset_index(drop=True)

            rec_rules = sorted_rules.head(10)
            for idx, r in rec_rules.iterrows():
                ant = (
                    ", ".join(sorted(list(r['antecedents'])))
                    if isinstance(r['antecedents'], (set, frozenset, list, tuple))
                    else str(r['antecedents'])
                )
                con = (
                    ", ".join(sorted(list(r['consequents'])))
                    if isinstance(r['consequents'], (set, frozenset, list, tuple))
                    else str(r['consequents'])
                )

                conf_raw = float(r['confidence'])
                conf_pct = conf_raw * 100
                lift_val = float(r['lift'])
                sup_pct = float(r['support']) * 100

                if lift_val >= 10 and conf_raw >= 0.80:
                    prio_text = 'PRIORITAS UTAMA (SANGAT TINGGI)'
                    bg_color = colors.HexColor('#FEF2F2')
                    border_color = colors.HexColor('#DC2626')
                elif lift_val >= 5 and conf_raw >= 0.60:
                    prio_text = 'PRIORITAS SEDANG'
                    bg_color = colors.HexColor('#FFFBEB')
                    border_color = colors.HexColor('#D97706')
                else:
                    prio_text = 'PRIORITAS STANDAR'
                    bg_color = colors.HexColor('#EFF6FF')
                    border_color = colors.HexColor('#2563EB')

                rec_content = [
                    [Paragraph(
                        f'<b>REKOMENDASI PRODUKSI #{idx+1}</b> &nbsp;&nbsp;|&nbsp;&nbsp; '
                        f'<font color="{border_color.hexval()}"><b>{prio_text}</b></font>',
                        style_body
                    )],
                    [Paragraph(
                        f'Apabila memproduksi/menyiapkan <b>[ {html.escape(ant)} ]</b>, '
                        f'disarankan juga memproduksi/menyiapkan '
                        f'<b>[ {html.escape(con)} ]</b>.',
                        style_body
                    )],
                    [Paragraph(
                        f'<b>Frekuensi Kemunculan Bersama :</b> {sup_pct:.2f}% &nbsp;|&nbsp; '
                        f'<b>Kemungkinan Muncul Bersama :</b> {conf_pct:.2f}% &nbsp;|&nbsp; '
                        f'<b>Kekuatan Hubungan :</b> {lift_val:.3f}',
                        style_small
                    )]
                ]
                rec_table = Table(rec_content, colWidths=[510])
                rec_table.setStyle(TableStyle([
                    ('BACKGROUND',(0,0),(-1,-1),bg_color),
                    ('BOX',(0,0),(-1,-1),1,border_color),
                    ('TOPPADDING',(0,0),(-1,-1),5),
                    ('BOTTOMPADDING',(0,0),(-1,-1),5),
                    ('LEFTPADDING',(0,0),(-1,-1),8),
                    ('RIGHTPADDING',(0,0),(-1,-1),8)
                ]))
                elements.append(KeepTogether([rec_table, Spacer(1,6)]))

            if len(sorted_rules) > 10:
                elements.append(Paragraph(
                    f'Ditampilkan 10 rekomendasi teratas dari total {len(sorted_rules):,} '
                    f'aturan berdasarkan kekuatan hubungan, confidence, dan support.',
                    style_small
                ))
        else:
            elements.append(Paragraph(
                'Belum tersedia rekomendasi perencanaan produksi karena tidak terdapat '
                'aturan asosiasi yang memenuhi kriteria hasil FP-Growth.',
                style_body
            ))
    else:
        elements.append(Paragraph(
            'Ringkasan FP-Growth belum tersedia pada saat laporan dibuat. '
            'Bagian ini tidak menjalankan pemodelan baru.',
            style_body
        ))

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()


# Set Page Config (Only call ONCE at the top level of script)
st.set_page_config(
    page_title="Data Mining Pola Transaksi Penjualan - FP-Growth",
    layout="wide",
    page_icon=None,
    initial_sidebar_state="expanded"
)

# Initialize Session State
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'analysis_started' not in st.session_state:
    st.session_state.analysis_started = False
if 'raw_data' not in st.session_state:
    st.session_state.raw_data = None

# Custom CSS for Frosted Glass Design Theme
MINIMAL_AESTHETIC_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stMarkdown {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        color: #0F172A;
    }

    /* Ambient Frosted Glass Main Background */
    .stApp {
        background: radial-gradient(circle at 12% 15%, rgba(191, 219, 254, 0.45) 0%, transparent 40%),
                    radial-gradient(circle at 88% 85%, rgba(221, 214, 254, 0.45) 0%, transparent 40%),
                    radial-gradient(circle at 50% 50%, rgba(224, 231, 255, 0.3) 0%, transparent 60%),
                    linear-gradient(135deg, #EEF2F6 0%, #F8FAFC 50%, #F1F5F9 100%) !important;
        background-attachment: fixed !important;
    }

    /* Reduce top padding */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 1200px;
    }

    /* Frosted Glass Metrics Cards */
    .metrics-card {
        background: rgba(255, 255, 255, 0.6) !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
        padding: 1.25rem 1.5rem;
        border-radius: 18px !important;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.04), inset 0 1px 0 0 rgba(255, 255, 255, 0.8) !important;
        border: 1px solid rgba(255, 255, 255, 0.75) !important;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }
    .metrics-card:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.08), inset 0 1px 0 0 rgba(255, 255, 255, 0.9) !important;
    }

    /* Frosted Glass Crisp Section Containers */
    .crisp-section {
        background: rgba(255, 255, 255, 0.55) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        padding: 1.5rem 1.75rem;
        border-radius: 20px !important;
        border: 1px solid rgba(255, 255, 255, 0.75) !important;
        border-left: 5px solid #2563EB !important;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.04), inset 0 1px 0 0 rgba(255, 255, 255, 0.8) !important;
    }
    .crisp-section h3 {
        margin-top: 0 !important;
        color: #0F172A !important;
        font-weight: 700 !important;
        font-size: 1.15rem !important;
    }

    .subtitle {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #475569;
        font-size: 0.98rem;
        line-height: 1.6;
        margin-bottom: 1.75rem;
    }

    /* Frosted Glass Sidebar Styling */
    [data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.45) !important;
        backdrop-filter: blur(24px) !important;
        -webkit-backdrop-filter: blur(24px) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.6) !important;
        box-shadow: 4px 0 24px 0 rgba(31, 38, 135, 0.03) !important;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 2rem !important;
    }

    /* Buttons with Glass Effect */
    .stButton > button {
        border-radius: 14px !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        padding: 0.6rem 1.35rem !important;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
        background: rgba(255, 255, 255, 0.6) !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        border: 1px solid rgba(255, 255, 255, 0.8) !important;
        color: #1E293B !important;
        box-shadow: 0 4px 12px rgba(31, 38, 135, 0.03) !important;
    }
    .stButton > button:hover {
        background: rgba(255, 255, 255, 0.85) !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(31, 38, 135, 0.08) !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(255, 255, 255, 0.3) !important;
        box-shadow: 0 8px 20px -4px rgba(37, 99, 235, 0.35) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #1D4ED8 0%, #4338CA 100%) !important;
        box-shadow: 0 12px 24px -4px rgba(37, 99, 235, 0.45) !important;
        transform: translateY(-2px) !important;
    }

    /* Frosted Inputs & Dropdowns */
    .stTextInput > div > div > input, .stSelectbox > div > div, .stNumberInput > div > div > input {
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.8) !important;
        background: rgba(255, 255, 255, 0.65) !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        color: #0F172A !important;
        box-shadow: 0 2px 8px rgba(31, 38, 135, 0.03) !important;
    }
    .stTextInput > div > div > input:focus, .stSelectbox > div > div:focus {
        border-color: #2563EB !important;
        background: rgba(255, 255, 255, 0.9) !important;
        box-shadow: 0 0 0 4px rgba(37, 99, 235, 0.12) !important;
    }

    /* Frosted Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px !important;
        background: rgba(255, 255, 255, 0.45) !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
        padding: 6px !important;
        border-radius: 16px !important;
        border: 1px solid rgba(255, 255, 255, 0.7) !important;
        box-shadow: 0 4px 16px rgba(31, 38, 135, 0.03) !important;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 12px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        color: #64748B !important;
        border: none !important;
        background-color: transparent !important;
        transition: all 0.2s ease !important;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(255, 255, 255, 0.85) !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        color: #0F172A !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05), inset 0 1px 0 rgba(255, 255, 255, 0.9) !important;
    }

    /* Table & Dataframe Frosted Container */
    [data-testid="stDataFrame"] {
        border-radius: 16px !important;
        border: 1px solid rgba(255, 255, 255, 0.7) !important;
        background: rgba(255, 255, 255, 0.55) !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
        overflow: hidden !important;
        box-shadow: 0 4px 16px rgba(31, 38, 135, 0.03) !important;
    }

    /* Image header styling */
    [data-testid="stImage"] img {
        width: 100%;
        max-height: 200px;
        object-fit: cover;
        border-radius: 20px;
        box-shadow: 0 8px 24px rgba(31, 38, 135, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.8);
    }

    /* Frosted Glass Expanders */
    [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.5) !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
        border: 1px solid rgba(255, 255, 255, 0.7) !important;
        border-radius: 16px !important;
        box-shadow: 0 4px 16px rgba(31, 38, 135, 0.03) !important;
    }

    /* Frosted Glass Login Card */
    .login-container {
        max-width: 440px;
        margin: 3rem auto;
        padding: 2.75rem 2.25rem;
        background: rgba(255, 255, 255, 0.65) !important;
        backdrop-filter: blur(24px) !important;
        -webkit-backdrop-filter: blur(24px) !important;
        border-radius: 24px !important;
        border: 1px solid rgba(255, 255, 255, 0.8) !important;
        box-shadow: 0 20px 40px 0 rgba(31, 38, 135, 0.08), inset 0 1px 0 0 rgba(255, 255, 255, 0.9) !important;
        text-align: center;
    }

    /* =========================================================
       Ultra-Modern Segmented Navigation Menu (Streamlit 1.58+)
       ========================================================= */
    /* Sidebar Navigation Outer Container Card */
    [data-testid="stSidebar"] [data-testid="stRadio"] {
        background: linear-gradient(145deg, rgba(255, 255, 255, 0.65) 0%, rgba(241, 245, 249, 0.4) 100%) !important;
        backdrop-filter: blur(24px) !important;
        -webkit-backdrop-filter: blur(24px) !important;
        padding: 1.1rem 1rem 1.25rem 1rem !important;
        border-radius: 24px !important;
        border: 1px solid rgba(255, 255, 255, 0.85) !important;
        box-shadow: 0 12px 36px -8px rgba(31, 38, 135, 0.08), inset 0 1.5px 0 0 rgba(255, 255, 255, 0.95) !important;
        margin-bottom: 1.2rem !important;
    }

    /* "Pilih Halaman:" Title / Widget Label inside Navigation Card */
    [data-testid="stSidebar"] [data-testid="stRadio"] > label,
    [data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stWidgetLabel"] p {
        font-weight: 800 !important;
        font-size: 0.78rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.09em !important;
        color: #1E293B !important;
        margin-bottom: 0.85rem !important;
        display: flex !important;
        align-items: center !important;
        gap: 6px !important;
    }
    
    [data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stWidgetLabel"]::before {
        content: "" !important;
        font-size: 0.85rem !important;
    }

    /* Radio Group Stack Container */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        gap: 0.75rem !important;
        background: transparent !important;
        padding: 2px !important;
    }

    /* Base Styling for Each Navigation Option Button/Label */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label,
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"],
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="segmented-control"] {
        display: flex !important;
        align-items: center !important;
        width: 100% !important;
        padding: 0.85rem 1.15rem !important;
        border-radius: 18px !important;
        background: rgba(255, 255, 255, 0.75) !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
        border: 1px solid rgba(255, 255, 255, 0.9) !important;
        box-shadow: 0 4px 14px rgba(31, 38, 135, 0.04), inset 0 1px 0 rgba(255, 255, 255, 0.9) !important;
        cursor: pointer !important;
        transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1) !important;
        margin: 0 !important;
        position: relative !important;
        overflow: hidden !important;
    }

    /* Hide standard circular radio dot across engines for sleek pill/card tab appearance */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child,
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label input[type="radio"],
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label div[data-baseweb="radio"] > div:first-child,
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
        display: none !important;
        visibility: hidden !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    /* Unselected Option Text Typography */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label p,
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label div[data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label span,
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] p {
        font-weight: 700 !important;
        font-size: 0.94rem !important;
        color: #334155 !important;
        margin: 0 !important;
        transition: all 0.22s ease !important;
        letter-spacing: -0.01em !important;
    }

    /* Hover Micro-interaction for Unselected Navigation Buttons */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover,
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {
        background: rgba(255, 255, 255, 0.96) !important;
        border-color: #3B82F6 !important;
        transform: translateY(-2px) scale(1.01) !important;
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.16), inset 0 1px 0 #FFFFFF !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover p,
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover p {
        color: #1D4ED8 !important;
    }

    /* ACTIVE / SELECTED NAVIGATION BUTTON STYLING */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked),
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[aria-checked="true"],
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"][aria-checked="true"] {
        background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 50%, #3B82F6 100%) !important;
        border: 1px solid rgba(255, 255, 255, 0.5) !important;
        box-shadow: 0 10px 28px -4px rgba(37, 99, 235, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.45) !important;
        transform: translateY(-2px) !important;
    }

    /* Left glowing active accent pill indicator */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked)::before,
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[aria-checked="true"]::before {
        content: "" !important;
        position: absolute !important;
        left: 0 !important;
        top: 20% !important;
        height: 60% !important;
        width: 4px !important;
        background: #FFFFFF !important;
        border-radius: 0 4px 4px 0 !important;
        box-shadow: 0 0 10px #FFFFFF !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p,
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[aria-checked="true"] p,
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) div[data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[aria-checked="true"] div[data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) span,
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[aria-checked="true"] span,
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"][aria-checked="true"] p {
        color: #FFFFFF !important;
        font-weight: 800 !important;
        text-shadow: 0 1px 3px rgba(0, 0, 0, 0.25) !important;
    }

    /* Horizontal Segmented Control for main area radio buttons (e.g. Upload Mode) */
    [data-testid="stRadio"]:has(div[role="radiogroup"][aria-orientation="horizontal"]) div[role="radiogroup"] {
        background: rgba(255, 255, 255, 0.5) !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
        padding: 6px !important;
        border-radius: 16px !important;
        border: 1px solid rgba(255, 255, 255, 0.75) !important;
        box-shadow: 0 4px 16px rgba(31, 38, 135, 0.03) !important;
        gap: 8px !important;
    }

    [data-testid="stRadio"]:has(div[role="radiogroup"][aria-orientation="horizontal"]) div[role="radiogroup"] > label {
        border-radius: 12px !important;
        padding: 0.5rem 1.1rem !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        transition: all 0.2s ease !important;
    }

    [data-testid="stRadio"]:has(div[role="radiogroup"][aria-orientation="horizontal"]) div[role="radiogroup"] > label:has(input:checked),
    [data-testid="stRadio"]:has(div[role="radiogroup"][aria-orientation="horizontal"]) div[role="radiogroup"] > label[aria-checked="true"] {
        background: rgba(255, 255, 255, 0.9) !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06) !important;
    }

    [data-testid="stRadio"]:has(div[role="radiogroup"][aria-orientation="horizontal"]) div[role="radiogroup"] > label:has(input:checked) p,
    [data-testid="stRadio"]:has(div[role="radiogroup"][aria-orientation="horizontal"]) div[role="radiogroup"] > label[aria-checked="true"] p {
        color: #2563EB !important;
        font-weight: 700 !important;
    }

    /* Primary Theme & Interactive Accent Overrides (Soft Blue/Indigo) */
    :root {
        --primary-color: #2563EB !important;
    }

    /* File Uploader Soft Frosted Styling */
    [data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.55) !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
        border-radius: 18px !important;
        border: 1px solid rgba(255, 255, 255, 0.8) !important;
        padding: 0.8rem !important;
        box-shadow: 0 4px 16px rgba(31, 38, 135, 0.03) !important;
    }
    [data-testid="stFileUploader"] section {
        border-color: #93C5FD !important;
        background: rgba(240, 246, 255, 0.45) !important;
        border-radius: 14px !important;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #2563EB !important;
        background: rgba(239, 246, 255, 0.8) !important;
    }

    /* Override st.error notifications away from harsh bright red to elegant soft alert box */
    [data-testid="stNotification"][aria-label="Error"], 
    div.stAlert:has(div[data-baseweb="notification"]),
    [data-testid="stAlert"] {
        background: rgba(239, 246, 255, 0.9) !important;
        backdrop-filter: blur(14px) !important;
        -webkit-backdrop-filter: blur(14px) !important;
        border: 1px solid #BFDBFE !important;
        border-left: 5px solid #2563EB !important;
        color: #1E3A8A !important;
        border-radius: 16px !important;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.08) !important;
    }
</style>
"""

st.markdown(MINIMAL_AESTHETIC_CSS, unsafe_allow_html=True)

# Minimalist Elegant Login Screen
if not st.session_state.logged_in:
    _, col_form, _ = st.columns([1, 1.8, 1])
    with col_form:
        
        st.markdown("<br><br>", unsafe_allow_html=True)
        # Display PT Restu Doro Mandiri logo/branding with fallback
        if os.path.exists("doro.jpeg"):
            st.image("doro.jpeg", width=120)
        else:
            st.markdown("""
            <div style="width:70px; height:70px; background:#EFF6FF; border-radius:16px; margin:0 auto 1.2rem auto; display:flex; align-items:center; justify-content:center; color:#2563EB; font-size:2rem; font-weight:800; border:1px solid #DBEAFE;">
                R
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown('<div style="font-size:1.4rem; font-weight:800; color:#0F172A; margin-bottom:0.25rem;">PT Restu Doro Mandiri</div>', unsafe_allow_html=True)
        st.markdown('<div style="font-size:0.88rem; color:#64748B; margin-bottom:2rem;">Analisis Pola Transaksi Penjualan FP-Growth</div>', unsafe_allow_html=True)
        
        user_input = st.text_input("Username", placeholder="Masukkan username...", key="login_user")
        pass_input = st.text_input("Password", type="password", placeholder="Masukkan password...", key="login_pass")
        
        st.write("")
        if st.button("Masuk", use_container_width=True, type="primary"):
            if (user_input == "admin" and pass_input == "admin") :
                st.session_state.logged_in = True
                st.toast("Selamat datang!")
                st.rerun()
            else:
                st.error(" Username atau password salah!")
                
        st.markdown("""
        <div style="margin-top: 2rem; font-size: 0.78rem; color: #94A3B8;">
           FARID - PT Restu Doro Mandiri &copy; 2026
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    st.stop()

# Main Banner Header Image / Header Fallback
if os.path.exists("head.jpg"):
    st.image("head.jpg", use_container_width=True)
else:
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(30, 41, 59, 0.88) 0%, rgba(15, 23, 42, 0.92) 100%); backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px); border: 1px solid rgba(255, 255, 255, 0.2); padding: 2rem 2.5rem; border-radius: 24px; color: #FFFFFF; margin-bottom: 1.2rem; box-shadow: 0 12px 32px rgba(15, 23, 42, 0.12);">
        <div style="display:inline-block; background:rgba(59, 130, 246, 0.25); border:1px solid rgba(147, 197, 253, 0.4); color:#93C5FD; font-size:0.75rem; font-weight:700; padding:4px 14px; border-radius:20px; letter-spacing:0.5px; margin-bottom:0.75rem; backdrop-filter: blur(8px);">
            DATA MINING & ANALITIK PENJUALAN
        </div>
        <h2 style="margin:0 0 0.5rem 0; font-size:1.65rem; font-weight:800; color:#FFFFFF;">PT Restu Doro Mandiri</h2>
        <p style="margin:0; font-size:0.92rem; color:#CBD5E1; max-width:700px; line-height:1.5;">
            Sistem Data Mining Pola Transaksi Penjualan menggunakan Algoritma FP-Growth untuk Identifikasi Kombinasi Produk & Perencanaan Produksi.
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="subtitle">Visualisasi hasil data mining berbasis web untuk mengidentifikasi pola kombinasi produk.</div>', unsafe_allow_html=True)

with st.sidebar:
    if os.path.exists("doro.jpeg"):
        st.image("doro.jpeg", use_container_width=True)
    st.markdown(
        """
        <div style="text-align:center;">
            <h3 style="margin-bottom:0; font-size:1.1rem; font-weight:700; color:#0F172A;">PT Restu Doro Mandiri</h3>
            <p style="color:#64748B; font-size:13px; margin-top:2px;">
                Engineering & Fabrikasi
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()
    menu = st.radio(
        "Pilih Halaman:",
        [" Analisis FP-Growth", " Dashboard"],
        index=0,
        help="Ganti halaman antara Analisis Keterkaitan Produk (FP-Growth) dan Dashboard Bulanan."
    )
    st.divider()

    # File Uploader Mode Selection in Sidebar
    st.markdown("###  Unggah Dataset")
    upload_mode = st.radio(
        "Mode Unggah Dataset:",
        ["Satu File (Single File)", "Banyak File (Multiple Files)"],
        index=0,
        help="Gunakan 'Satu File' untuk menganalisis satu dataset tunggal, atau 'Banyak File' untuk menggabungkan beberapa file penjualan sekaligus."
    )

    accept_multiple = (upload_mode == "Banyak File (Multiple Files)")

    uploaded_files = st.file_uploader(
        "Upload file Excel/CSV (.xlsx, .xls, .csv):",
        type=["xlsx", "xls", "csv"],
        accept_multiple_files=accept_multiple,
        help="Pastikan file memiliki kolom dengan nama 'No Invoice' dan 'Item' agar proses pola berjalan lancar!"
    )
    st.divider()
    
    # Sidebar Parameters (Unified for both Dashboard and Analisis FP-Growth)
    st.markdown("###  Pengaturan Model FP-Growth")
    st.markdown("<p style='font-size:0.85rem; color:#475569;'>Atur kriteria statistik dan parameter pemisah item di bawah ini (tersinkronisasi ke seluruh analisis):</p>", unsafe_allow_html=True)
    
    min_support = st.number_input(
        "Minimum Support (Persentase Kemunculan)",
        min_value=0.001,
        max_value=0.500,
        value=0.010,
        step=0.001,
        format="%.3f",
        help="Proporsi kemunculan produk dalam seluruh transaksi. Contoh: 0.010 berarti produk harus muncul minimal di 1% dari total transaksi."
    )
    
    min_confidence = st.number_input(
        "Minimum Confidence (Akurasi Hubungan)",
        min_value=0.10,
        max_value=1.00,
        value=0.30,
        step=0.05,
        format="%.2f",
        help="Tingkat keyakinan/keakuratan hubungan sebab-akibat. Contoh: 0.30 berarti minimal 30% keakuratan."
    )

    sidebar_delim_choice = st.selectbox(
        "Karakter Pemisah Item (Delimiter):",
        options=["Plus (+)", "Koma (,)", "Titik Koma (;)", "Titik Tengah (·)", "Garis Miring (/)", "Kustom (Input Manual)"],
        index=0,
        help="Simbol/karakter pemisah beberapa nama produk dalam satu transaksi/invoice."
    )
    
    if sidebar_delim_choice == "Plus (+)":
        selected_delim = "+"
    elif sidebar_delim_choice == "Koma (,)":
        selected_delim = ","
    elif sidebar_delim_choice == "Titik Koma (;)":
        selected_delim = ";"
    elif sidebar_delim_choice == "Titik Tengah (·)":
        selected_delim = "·"
    elif sidebar_delim_choice == "Garis Miring (/)":
        selected_delim = "/"
    else:
        custom_val = st.text_input("Karakter Pemisah Kustom:", value="+", max_chars=3, help="Ketik simbol pemisah kustom (misal: / atau |)")
        selected_delim = custom_val if custom_val else "+"

    with st.expander("ℹ️ Kamus Istilah Parameter"):
        st.markdown("""
        - **Support**: Seberapa sering produk/kombinasi muncul dalam total transaksi.
        - **Confidence**: Kepastian produk B dibeli saat produk A dibeli.
        - **Lift Ratio**: Kekuatan asosiasi. Nilai di atas 1 menandakan hubungan keterkaitan positif yang kuat.
        """)
    st.divider()
    
    # Logout action button placed strictly at the bottom
    st.markdown("###  Akses Akun")
    if st.button("Logout", type="secondary", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.analysis_started = False
        st.session_state.raw_data = None
        st.toast("Berhasil keluar dari sistem.")
        st.rerun()
    st.divider()

# Standardize files list to process
files_to_process = []
if accept_multiple:
    if uploaded_files: # it is a list of file objects
        files_to_process = uploaded_files
else:
    if uploaded_files: # it is a single file object
        files_to_process = [uploaded_files]

if files_to_process:
    # Read Files
    try:
        current_names = [f.name for f in files_to_process]
        if st.session_state.raw_data is None or 'prev_file_names' not in st.session_state or st.session_state.prev_file_names != current_names:
            dfs = []
            for uf in files_to_process:
                if uf.name.endswith('.csv'):
                    df_temp = pd.read_csv(uf)
                else:
                    df_temp = pd.read_excel(uf)
                
                # Standardize column headers automatically
                df_temp = standardize_columns(df_temp)
                
                # Check columns 'No Invoice' and 'Item'
                if 'No Invoice' not in df_temp.columns or 'Item' not in df_temp.columns:
                    st.error(f" Kolom 'No Invoice' atau 'Item' tidak ditemukan dalam berkas: **{uf.name}**! Harap periksa format header dataset Anda.")
                    st.stop()
                    
                dfs.append(df_temp)
                
            # Combine all dataframes
            st.session_state.raw_data = pd.concat(dfs, ignore_index=True)
            st.session_state.prev_file_names = current_names
            st.session_state.analysis_started = False # Reset on new files
            
        df_raw = st.session_state.raw_data.copy()
        df_raw = standardize_columns(df_raw)

        # Nilai default agar aman digunakan pada setiap rerun Streamlit.
        # Pada halaman Analisis FP-Growth nilai ini akan diganti oleh selectbox.
        selected_period_fpg = "Semua Bulan"
        
        file_names_str = ", ".join(current_names)
        st.success(f" Berhasil membaca dan menggabungkan file ({len(current_names)} file): **{file_names_str}**")
        
        # Column validation
        if 'No Invoice' not in df_raw.columns or 'Item' not in df_raw.columns:
            st.error(" Kolom 'No Invoice' atau 'Item' tidak ditemukan dalam berkas! Harap periksa format header dataset Anda.")
        elif menu == " Dashboard":
            # --- 1. RINGKASAN HASIL PEMODELAN FP-GROWTH ON DASHBOARD ---
            fpg_res = get_or_compute_fpg_results(df_raw)
            
            st.markdown('<div class="crisp-section" style="border-left-color: #2563EB; margin-bottom: 1.2rem;">'
                        '<h3> Ringkasan Hasil FP-Growth</h3>'
                        '<p style="color:#64748B; margin: 4px 0 0 0; font-size:0.9rem;">Hasil analisis keterkaitan antar produk dan rekomendasi prioritas perencanaan produksi berdasarkan algoritma FP-Growth.</p></div>', unsafe_allow_html=True)
            
            if fpg_res is not None and fpg_res['rules_df'] is not None and len(fpg_res['rules_df']) > 0:
                rules = fpg_res['rules_df']
                total_rules = len(rules)
                frequent_itemsets = fpg_res.get('frequent_itemsets', pd.DataFrame())
                total_uniques = fpg_res.get('total_uniques', len(df_raw['No Invoice'].unique()))
                multi_uniques = fpg_res.get('multi_uniques', 1)
                single_uniques = fpg_res.get('single_uniques', 0)
                
                if frequent_itemsets is not None and not frequent_itemsets.empty and 'itemsets' in frequent_itemsets.columns:
                    combo_items_df = frequent_itemsets[frequent_itemsets['itemsets'].apply(lambda x: len(x) > 1)]
                    total_combos = len(combo_items_df)
                else:
                    total_combos = 0
                total_variations = fpg_res.get('total_variations', 0)
                
                # KPI metrics for modeling
                m1, m2, m3 = st.columns(3)
                with m1:
                    st.markdown(f"""
                    <div class="metrics-card" style="border-top: 3px solid #2563EB; margin-bottom: 1rem;">
                        <h4 style="color:#64748B; margin: 0; font-size:0.85rem; font-weight:600;">Total Pola Hubungan</h4>
                        <p style="font-size:1.8rem; font-weight:800; color:#1E3A8A; margin: 4px 0 0 0;">{total_rules:,}</p>
                        <span style="font-size:0.75rem; color:#94A3B8;">Aturan Terpenuhi (Lift > 1)</span>
                    </div>
                    """, unsafe_allow_html=True)
                with m2:
                    st.markdown(f"""
                    <div class="metrics-card" style="border-top: 3px solid #10B981; margin-bottom: 1rem;">
                        <h4 style="color:#64748B; margin: 0; font-size:0.85rem; font-weight:600;">Total Kombinasi</h4>
                        <p style="font-size:1.8rem; font-weight:800; color:#065F46; margin: 4px 0 0 0;">{total_combos:,}</p>
                        <span style="font-size:0.75rem; color:#94A3B8;">Kombinasi Sering Dibeli</span>
                    </div>
                    """, unsafe_allow_html=True)
                with m3:
                    st.markdown(f"""
                    <div class="metrics-card" style="border-top: 3px solid #8B5CF6; margin-bottom: 1rem;">
                        <h4 style="color:#64748B; margin: 0; font-size:0.85rem; font-weight:600;">Variasi Produk</h4>
                        <p style="font-size:1.8rem; font-weight:800; color:#5B21B6; margin: 4px 0 0 0;">{total_variations:,}</p>
                        <span style="font-size:0.75rem; color:#94A3B8;">Jenis Item Unik Dianalisis</span>
                    </div>
                    """, unsafe_allow_html=True)

                # Tabs for FP-Growth Results in Dashboard
                d_tab1, d_tab2, d_tab3 = st.tabs([
                    "Produk Signifikan",
                    "Frekuensi Produk & Kombinasi Terlaris",
                    "Rekomendasi Perencanaan Produksi"
                ])

                # --- TAB 1: PRODUK SIGNIFIKAN ---
                with d_tab1:
                    st.write("##### Aturan Asosiasi Penjualan (Produk Signifikan)")
                    
                    best_rule = rules.sort_values(by=['lift', 'confidence', 'support'], ascending=[False, False, False]).iloc[0]
                    ant_best = ", ".join(sorted(list(best_rule['antecedents']))) if isinstance(best_rule['antecedents'], (set, frozenset, list)) else str(best_rule['antecedents'])
                    con_best = ", ".join(sorted(list(best_rule['consequents']))) if isinstance(best_rule['consequents'], (set, frozenset, list)) else str(best_rule['consequents'])
                    conf_best = best_rule['confidence'] * 100
                    
                    st.markdown(f"""
                    <div style="background-color:#EFF6FF; border:1px solid #BFDBFE; border-left:4px solid #2563EB; padding:14px 16px; border-radius:10px; margin-bottom:16px;">
                        <h4 style="color:#1E3A8A; margin-top:0; margin-bottom:6px; font-size:0.95rem; font-weight:700;"> Ringkasan Pola Hubungan Produk Terkuat:</h4>
                        <p style="font-size:0.88rem; color:#1E40AF; line-height:1.5; margin-bottom:0;">
                            Berdasarkan hasil analisis FP-Growth, ditemukan <strong>{total_rules} pola hubungan produk</strong> yang signifikan. 
                            Pola terkuat menunjukkan bahwa pelanggan yang membeli <strong>{ant_best}</strong> juga membeli <strong>{con_best}</strong> pada transaksi yang sama dengan tingkat kepastian <strong>{conf_best:.2f}% (Confidence)</strong>.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                    disp_rules_dash = rules.copy()
                    disp_rules_dash['antecedents'] = disp_rules_dash['antecedents'].apply(lambda x: ", ".join(sorted(list(x))) if isinstance(x, (set, frozenset, list)) else str(x))
                    disp_rules_dash['consequents'] = disp_rules_dash['consequents'].apply(lambda x: ", ".join(sorted(list(x))) if isinstance(x, (set, frozenset, list)) else str(x))
                    disp_rules_dash = disp_rules_dash.sort_values(by=['lift', 'confidence', 'support'], ascending=[False, False, False])

                    formatted_dash_rules = disp_rules_dash[['antecedents', 'consequents', 'support', 'confidence', 'lift']].rename(columns={
                        'antecedents': 'Jika Membeli (Antecedent)',
                        'consequents': 'Maka Juga Membeli (Consequent)',
                        'support': 'Support (%)',
                        'confidence': 'Confidence (%)',
                        'lift': 'Lift (Kekuatan Relasi)'
                    })
                    formatted_dash_rules['Support (%)'] = formatted_dash_rules['Support (%)'] * 100
                    formatted_dash_rules['Confidence (%)'] = formatted_dash_rules['Confidence (%)'] * 100

                    st.dataframe(
                        formatted_dash_rules.style.format({
                            "Support (%)": "{:.2f}%",
                            "Confidence (%)": "{:.2f}%",
                            "Lift (Kekuatan Relasi)": "{:.3f}"
                        }),
                        use_container_width=True
                    )
                    st.caption(f"Menampilkan total **{len(formatted_dash_rules)}** aturan keterkaitan produk terpilih.")

                    with st.expander("Lihat Penjelasan Setiap Pola Hubungan"):
                        search_dash_exp = st.text_input("Cari Nama Produk pada Penjelasan Pola:", "", key="search_dash_exp_key")
                        for idx, row in disp_rules_dash.reset_index(drop=True).iterrows():
                            ant_list = str(row['antecedents'])
                            con_list = str(row['consequents'])
                            if search_dash_exp:
                                if search_dash_exp.strip().upper() not in ant_list.upper() and search_dash_exp.strip().upper() not in con_list.upper():
                                    continue
                            supp_pct = row['support'] * 100
                            conf_pct = row['confidence'] * 100
                            freq_val = int(round(row['support'] * multi_uniques))
                            st.markdown(f"""
                            <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 12px 14px; border-radius: 10px; margin-bottom: 12px;">
                                <strong style="color: #1E3A8A; font-size: 0.88rem; display: block; margin-bottom: 4px;"> Pola Hubungan #{idx+1}</strong>
                                <div style="font-size: 0.98rem; font-weight: 700; color: #0F766E; margin-bottom: 6px;">
                                    {ant_list} &rarr; {con_list}
                                </div>
                                <p style="font-size: 0.85rem; color: #334155; line-height: 1.5; margin: 0;">
                                    <strong>{conf_pct:.2f}%</strong> pelanggan yang membeli <strong>{ant_list}</strong> juga membeli <strong>{con_list}</strong>. 
                                    Kombinasi ini muncul pada <strong>{freq_val:,} transaksi</strong> (<strong>{supp_pct:.2f}%</strong> support).
                                </p>
                            </div>
                            """, unsafe_allow_html=True)

                # --- TAB 2: FREKUENSI PRODUK & KOMBINASI TERLARIS ---
                with d_tab2:
                    st.write("##### Frekuensi Kemunculan Produk & Kombinasi Terlaris")
                    st.caption("Peringkat produk tunggal yang paling sering dibeli serta kombinasi pasangan produk terlaris berdasarkan transaksi.")

                    total_all_invoices = df_raw['No Invoice'].astype(str).nunique() if 'No Invoice' in df_raw.columns else 1
                    clean_auto_delim = auto_detect_delimiter(df_raw['Item']) if 'Item' in df_raw.columns else '+'

                    df_raw_clean = df_raw[['No Invoice', 'Item']].dropna()
                    df_raw_clean['No Invoice'] = df_raw_clean['No Invoice'].astype(str).str.strip()
                    df_raw_clean['Item'] = df_raw_clean['Item'].astype(str).str.strip().str.upper()
                    df_raw_clean['Item_List'] = df_raw_clean['Item'].apply(lambda x: [i.strip() for i in str(x).split(clean_auto_delim) if i.strip()])
                    df_raw_clean['Item_Count'] = df_raw_clean['Item_List'].apply(len)

                    df_raw_items_exploded = df_raw_clean.explode('Item_List')
                    df_raw_items_exploded['Item_List'] = df_raw_items_exploded['Item_List'].astype(str).str.strip()
                    df_raw_items_exploded = df_raw_items_exploded[(df_raw_items_exploded['Item_List'] != '') & (df_raw_items_exploded['Item_List'].str.upper() != 'NAN')]
                    df_raw_items_exploded = df_raw_items_exploded.drop_duplicates(subset=['No Invoice', 'Item_List'])

                    item_total_tx = df_raw_items_exploded.groupby('Item_List')['No Invoice'].nunique()
                    item_single_tx = df_raw_items_exploded[df_raw_items_exploded['Item_Count'] == 1].groupby('Item_List')['No Invoice'].nunique()
                    item_multi_tx = df_raw_items_exploded[df_raw_items_exploded['Item_Count'] > 1].groupby('Item_List')['No Invoice'].nunique()

                    single_items_freq = pd.DataFrame({
                        'Nama Produk': item_total_tx.index,
                        'Total Transaksi (Kali)': item_total_tx.values,
                        'Item Tunggal (Beli Sendiri)': item_total_tx.index.map(lambda x: item_single_tx.get(x, 0)),
                        'Item Majemuk (Beli Bersama)': item_total_tx.index.map(lambda x: item_multi_tx.get(x, 0)),
                    })
                    single_items_freq['Support Total (%)'] = (single_items_freq['Total Transaksi (Kali)'] / total_all_invoices) * 100 if total_all_invoices > 0 else 0.0
                    single_items_freq = single_items_freq.sort_values(by='Total Transaksi (Kali)', ascending=False).reset_index(drop=True)

                    if frequent_itemsets is not None and not frequent_itemsets.empty and 'itemsets' in frequent_itemsets.columns:
                        combo_items = frequent_itemsets[frequent_itemsets['itemsets'].apply(lambda x: len(x) > 1)].copy()
                    else:
                        combo_items = pd.DataFrame()

                    if not combo_items.empty:
                        combo_items['Kombinasi Produk'] = combo_items['itemsets'].apply(
                            lambda x: " + ".join(sorted(list(x))) if isinstance(x, (set, frozenset, list)) else str(x)
                        )
                        combo_items['Jumlah Transaksi (Kali)'] = (combo_items['support'] * multi_uniques).round().astype(int)
                        combo_items['Persentase Populer (Support)'] = combo_items['support'] * 100
                        combo_items = combo_items.sort_values(by='support', ascending=False).reset_index(drop=True)

                    col_f1_dash, col_f2_dash = st.columns(2)

                    with col_f1_dash:
                        st.markdown("###### Produk Tunggal Terpopuler (Sering Dibeli)")
                        if not single_items_freq.empty:
                            top_singles = single_items_freq.head(3)
                            for s_idx, s_row in top_singles.iterrows():
                                s_name = s_row['Nama Produk']
                                s_count = s_row['Total Transaksi (Kali)']
                                s_supp = s_row['Support Total (%)']
                                s_single_cnt = s_row['Item Tunggal (Beli Sendiri)']
                                s_multi_cnt = s_row['Item Majemuk (Beli Bersama)']
                                st.markdown(f"""
                                <div style="background-color:#FFFFFF; border:1px solid #E2E8F0; border-left: 4px solid #10B981; padding: 10px 14px; border-radius: 10px; margin-bottom: 0.8rem;">
                                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                        <span style="font-size:0.75rem; font-weight:700; color:#059669; background:#ECFDF5; padding:2px 8px; border-radius:10px;">
                                            PERINGKAT #{s_idx+1}
                                        </span>
                                        <span style="font-size:0.8rem; font-weight:700; color:#059669;">
                                            {s_supp:.2f}% Support
                                        </span>
                                    </div>
                                    <div style="font-weight:700; color:#1E293B; font-size:0.92rem; margin: 6px 0 4px 0; word-break:break-word;">
                                        {s_name}
                                    </div>
                                    <div style="font-size:0.8rem; color:#64748B;">
                                         Total Dibeli: <strong style="color:#065F46;">{s_count:,} transaksi</strong>
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)

                            with st.expander("Lihat Tabel Lengkap Frekuensi Seluruh Produk", expanded=False):
                                disp_s = single_items_freq.copy()
                                disp_s['No.'] = range(1, len(disp_s) + 1)
                                disp_s = disp_s[['No.', 'Nama Produk', 'Total Transaksi (Kali)', 'Support Total (%)']]
                                st.dataframe(
                                    disp_s.style.format({
                                        "Total Transaksi (Kali)": "{:,} kali",
                                        "Support Total (%)": "{:.2f}%"
                                    }).background_gradient(cmap="Blues", subset=["Total Transaksi (Kali)"]),
                                    use_container_width=True,
                                    hide_index=True
                                )
                        else:
                            st.info(" Tidak ada data produk.")

                    with col_f2_dash:
                        st.markdown("###### Kombinasi Produk yang Sering Dibeli Bersama")
                        if not combo_items.empty:
                            top_combos = combo_items.head(3)
                            for c_idx, c_row in top_combos.iterrows():
                                c_combo_name = c_row['Kombinasi Produk']
                                c_tx_count = c_row['Jumlah Transaksi (Kali)']
                                c_supp_pct = c_row['Persentase Populer (Support)']
                                
                                items_split = c_combo_name.split(" + ")
                                pills_html = " + ".join([f'<span style="background-color:#DBEAFE; color:#1E40AF; padding:2px 8px; border-radius:12px; font-weight:600; font-size:0.78rem;">{it}</span>' for it in items_split])
                                
                                st.markdown(f"""
                                <div style="background-color:#FFFFFF; border:1px solid #E2E8F0; border-left: 4px solid #2563EB; padding: 10px 14px; border-radius: 10px; margin-bottom: 0.8rem;">
                                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                                        <span style="font-size:0.75rem; font-weight:700; color:#2563EB; background:#EFF6FF; padding:2px 8px; border-radius:10px;">
                                            PERINGKAT #{c_idx+1}
                                        </span>
                                        <span style="font-size:0.8rem; font-weight:700; color:#2563EB;">
                                            {c_supp_pct:.2f}% Support
                                        </span>
                                    </div>
                                    <div style="margin: 6px 0 4px 0; line-height:1.5;">
                                        {pills_html}
                                    </div>
                                    <div style="font-size:0.8rem; color:#64748B;">
                                        Dibeli Bersama: <strong style="color:#1E3A8A;">{c_tx_count:,} kali</strong> ({c_supp_pct:.2f}% dari transaksi)
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)

                            with st.expander("Lihat Tabel Lengkap Kombinasi Pasangan Produk", expanded=False):
                                disp_c = combo_items.copy()
                                disp_c['No.'] = range(1, len(disp_c) + 1)
                                disp_c = disp_c[['No.', 'Kombinasi Produk', 'Jumlah Transaksi (Kali)', 'Persentase Populer (Support)']]
                                st.dataframe(
                                    disp_c.style.format({
                                        "Jumlah Transaksi (Kali)": "{:,} kali",
                                        "Persentase Populer (Support)": "{:.2f}%"
                                    }).background_gradient(cmap="Oranges", subset=["Jumlah Transaksi (Kali)"]),
                                    use_container_width=True,
                                    hide_index=True
                                )
                        else:
                            st.info(" Belum ditemukan kombinasi pasangan produk yang sering dibeli bersama.")

                # --- TAB 3: REKOMENDASI PERENCANAAN PRODUKSI ---
                with d_tab3:
                    st.write("##### Rekomendasi Perencanaan Produksi")
                    st.caption("Rekomendasi tindakan operasional persiapan stok & jadwal produksi berdasarkan asosiasi produk.")

                    all_rules = rules.reset_index(drop=True)
                    total_r = len(rules)

                    col_rec_title, col_rec_opt = st.columns([2, 1])
                    with col_rec_title:
                        st.markdown(f"Ditemukan **{total_r} rekomendasi kombinasi produksi**:")
                    with col_rec_opt:
                        if total_r > 10:
                            show_all_rec = st.checkbox("Tampilkan Seluruh Kombinasi", value=False, key="show_all_dash_rec_tab")
                        else:
                            show_all_rec = True

                    rules_to_show = all_rules if show_all_rec else all_rules.head(10)

                    for idx, row in rules_to_show.iterrows():
                        ant = ", ".join(sorted(list(row['antecedents']))) if isinstance(row['antecedents'], (set, frozenset, list)) else str(row['antecedents'])
                        con = ", ".join(sorted(list(row['consequents']))) if isinstance(row['consequents'], (set, frozenset, list)) else str(row['consequents'])
                        conf_pct = row['confidence'] * 100
                        conf_raw = row['confidence']
                        lift_val = row['lift']
                        sup_pct = row['support'] * 100

                        if lift_val >= 10 and (conf_raw >= 0.80 or conf_pct >= 80):
                            priority_badge = " PRIORITAS UTAMA (SANGAT TINGGI)"
                            badge_bg = "#DC2626"
                            border_color = "#DC2626"
                            card_bg = "#FEF2F2"
                        elif lift_val >= 5 and (conf_raw >= 0.60 or conf_pct >= 60):
                            priority_badge = " PRIORITAS SEDANG"
                            badge_bg = "#D97706"
                            border_color = "#D97706"
                            card_bg = "#FFFBEB"
                        else:
                            priority_badge = " PRIORITAS STANDAR"
                            badge_bg = "#2563EB"
                            border_color = "#2563EB"
                            card_bg = "#EFF6FF"

                        st.markdown(f"""
                        <div style="background-color: {card_bg}; border-left: 5px solid {border_color}; border: 1px solid #E2E8F0; padding: 0.9rem 1.1rem; border-radius: 10px; margin-bottom: 0.8rem;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 6px; flex-wrap:wrap; gap:8px;">
                                <strong style="color:#1E293B; font-size: 0.92rem;"> REKOMENDASI PRODUKSI #{idx+1}</strong>
                                <span style="background-color:{badge_bg}; color:#FFFFFF; padding: 3px 10px; border-radius: 16px; font-weight:700; font-size:0.72rem; letter-spacing:0.4px;">
                                    {priority_badge}
                                </span>
                            </div>
                            <p style="margin:2px 0; font-size:0.92rem; color:#1F2937; line-height:1.5;">
                                Jika memproduksi/menjual <strong style="color:#0F766E;">[ {ant} ]</strong>, disarankan juga menyiapkan ketersediaan <strong style="color:#B45309;">[ {con} ]</strong>.
                            </p>
                            <div style="margin-top:8px; display:flex; flex-wrap:wrap; gap:12px; font-size:0.8rem; color:#4B5563;">
                                <span> Frekuensi Kemunculan Bersama:<strong>{sup_pct:.2f}%</strong></span>
                                <span> Kemungkinan Muncul Bersama: <strong>{conf_pct:.2f}%</strong></span>
                                <span> Kekuatan Hubungan: <strong>{lift_val:.3f}</strong></span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    if total_r > 10 and not show_all_rec:
                        st.info(f" Menampilkan **10 dari total {total_r}** rekomendasi kombinasi teratas. Centang **'Tampilkan Seluruh Kombinasi'** untuk melihat semuanya.")

            else:
                st.info(" **Informasi FP-Growth:** Sebagian besar transaksi berupa pembelian tunggal atau belum ditemukan keterkaitan antar produk dengan ambang batas default. Anda dapat melakukan kustomisasi parameter pada menu **Analisis FP-Growth**.")

            st.write("---")

            # --- 2. DASHBOARD TREN & ANALISIS PENJUALAN BULANAN ---
            st.markdown('<div class="crisp-section" style="border-left-color: #8B5CF6;">'
                        '<h3> Dashboard Tren & Analisis Penjualan Bulanan</h3>'
                        '<p style="color:#64748B; margin: 4px 0 0 0; font-size:0.9rem;">Halaman dashboard untuk melihat perkembangan tren transaksi per bulan dan rincian produk yang dianalisis dari nomor invoice.</p></div>', unsafe_allow_html=True)
            
            # Prepare dataframe
            df_dash = df_raw.copy()
            df_dash.columns = df_dash.columns.str.strip()
            
            # Clean and keep relevant
            df_dash = df_dash[['No Invoice', 'Item']].dropna()
            df_dash['Item'] = df_dash['Item'].astype(str).str.strip().str.upper()
            
            # Extract month & year
            months = []
            years = []
            month_names = {
                1: "Januari", 2: "Februari", 3: "Maret", 4: "April", 5: "Mei", 6: "Juni",
                7: "Juli", 8: "Agustus", 9: "September", 10: "Oktober", 11: "November", 12: "Desember"
            }
            
            for idx, row in df_dash.iterrows():
                inv = row['No Invoice']
                m, y = parse_invoice_date(inv)
                months.append(m)
                years.append(y)
                
            df_dash['Bulan_Num'] = months
            df_dash['Tahun'] = years
            df_dash['Bulan'] = df_dash['Bulan_Num'].map(month_names).fillna("Lain-lain")
            df_dash['Tahun_Label'] = df_dash['Tahun'].apply(safe_year_label)
            
            # Period String
            def get_period_str(row):
                b = row['Bulan']
                t = row['Tahun_Label']
                if b == "Lain-lain" or t == "Lain-lain":
                    return "Tidak Terdeteksi"
                return f"{b} {t}"
                
            df_dash['Periode'] = df_dash.apply(get_period_str, axis=1)
            
            # Define valid_dates_group globally for dashboard calculations
            valid_dates_group = df_dash[df_dash['Bulan_Num'].notna() & df_dash['Tahun'].notna() & (df_dash['Tahun_Label'] != "Lain-lain")]
            
            # Explode items for individual count automatically
            clean_dash_delim = auto_detect_delimiter(df_dash['Item'])
            
            df_dash_exploded = df_dash.copy()
            df_dash_exploded['Item_List'] = df_dash_exploded['Item'].apply(lambda x: [i.strip() for i in x.split(clean_dash_delim) if i.strip()])
            df_dash['Jumlah_Item'] = df_dash_exploded['Item_List'].apply(len)
            
            df_dash_items = df_dash_exploded.explode('Item_List')
            df_dash_items['Item_List'] = df_dash_items['Item_List'].astype(str).str.strip()
            
            # Period selector unified right here
            if not valid_dates_group.empty:
                sorted_p_df = valid_dates_group.groupby(['Tahun', 'Bulan_Num', 'Periode']).size().reset_index()
                sorted_p_df = sorted_p_df.sort_values(by=['Tahun', 'Bulan_Num'])
                periods_list = sorted_p_df['Periode'].unique().tolist()
            else:
                periods_list = []
                
            options_periods = ["Semua Bulan"] + periods_list
            if "Tidak Terdeteksi" in df_dash['Periode'].values:
                options_periods.append("Tidak Terdeteksi")
                
            selected_period = st.selectbox(
                " Pilih Periode Bulan untuk Dianalisis pada Dashboard:",
                options_periods,
                index=0,
                key="dash_period_select",
                help="Pilih periode bulan untuk menyaring seluruh grafik, indikator kinerja (KPI), dan rincian transaksi."
            )

            # Filter Data by selected_period
            if selected_period == "Semua Bulan":
                df_filtered = df_dash
                df_filtered_items = df_dash_items
            else:
                df_filtered = df_dash[df_dash['Periode'] == selected_period]
                df_filtered_items = df_dash_items[df_dash_items['Periode'] == selected_period]

            # 1. KPI Cards for selected_period
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"""
                <div class="metrics-card" style="border-top: 3px solid #2563EB; margin-bottom: 1rem;">
                    <h4 style="color:#64748B; margin: 0; font-size:0.85rem; font-weight:600;">Total Transaksi</h4>
                    <p style="font-size:1.8rem; font-weight:800; color:#1E3A8A; margin: 4px 0 0 0;">{df_filtered['No Invoice'].nunique():,}</p>
                    <span style="font-size:0.75rem; color:#94A3B8;">Invoice Unik ({selected_period})</span>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class="metrics-card" style="border-top: 3px solid #10B981; margin-bottom: 1rem;">
                    <h4 style="color:#64748B; margin: 0; font-size:0.85rem; font-weight:600;">Total Item Terjual</h4>
                    <p style="font-size:1.8rem; font-weight:800; color:#065F46; margin: 4px 0 0 0;">{df_filtered_items.shape[0]:,}</p>
                    <span style="font-size:0.75rem; color:#94A3B8;">Kuantitas Kumulatif ({selected_period})</span>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown(f"""
                <div class="metrics-card" style="border-top: 3px solid #8B5CF6; margin-bottom: 1rem;">
                    <h4 style="color:#64748B; margin: 0; font-size:0.85rem; font-weight:600;">Variasi Produk Unik</h4>
                    <p style="font-size:1.8rem; font-weight:800; color:#5B21B6; margin: 4px 0 0 0;">{df_filtered_items['Item_List'].nunique():,}</p>
                    <span style="font-size:0.75rem; color:#94A3B8;">Jenis Item ({selected_period})</span>
                </div>
                """, unsafe_allow_html=True)

            # Executive Summary (Kesimpulan Deskriptif Utama)
            total_tx_count = df_filtered['No Invoice'].nunique()

            st.markdown(f"""
            <div style="background-color:#FFFFFF; border:1px solid #E2E8F0; padding:16px; border-radius:12px; margin-top:10px; margin-bottom:20px;">
                <h4 style="color:#0F172A; margin-top:0; margin-bottom:8px; font-size:0.95rem; font-weight:700;"> Kesimpulan Eksekutif Ringkasan Kinerja Transaksi ({selected_period})</h4>
                <p style="font-size:0.88rem; color:#475569; line-height:1.6; margin-bottom:0;">
                    Pada periode <strong>{selected_period}</strong>, PT Restu Doro Mandiri mencatatkan total aktivitas bisnis sebanyak <strong>{total_tx_count:,} transaksi unik (invoice)</strong> dengan total volume fisik produk yang keluar dari gudang mencapai <strong>{df_filtered_items.shape[0]:,} unit item</strong>. 
                </p>
            </div>
            """, unsafe_allow_html=True)
            st.write("")

            # Save dashboard report button
            dash_report_pdf = generate_dashboard_report_pdf(df_filtered, df_filtered_items, selected_period, fpg_results=fpg_res)
            st.download_button(
                label=f" Simpan Laporan Tren Penjualan - {selected_period} (.pdf)",
                data=dash_report_pdf,
                file_name=f"Laporan_Tren_Penjualan_{selected_period.replace(' ', '_')}.pdf",
                mime="application/pdf",
                use_container_width=True,
                help="Klik untuk mengunduh dokumen PDF resmi rincian variasi produk terlaris, total produk terjual, dan persentase support untuk periode terpilih."
            )
            st.write("")

            # 2. Charts
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.write(" **Tren Jumlah Transaksi per Bulan berdasarkan No Invoice**")

                if not valid_dates_group.empty:

                    # Data transaksi per bulan
                    trend_data = (
                        valid_dates_group
                        .groupby(
                            ['Tahun', 'Bulan_Num', 'Periode']
                        )['No Invoice']
                        .nunique()
                        .reset_index()
                    )

                    # Urutkan berdasarkan tahun dan nomor bulan
                    trend_data = (
                        trend_data
                        .sort_values(
                            by=['Tahun', 'Bulan_Num'],
                            ascending=[True, True]
                        )
                        .reset_index(drop=True)
                    )

                    # Simpan urutan periode sesuai kronologi
                    periode_order = trend_data['Periode'].tolist()

                    # Data untuk chart
                    trend_chart_data = pd.DataFrame({
                        'Periode': trend_data['Periode'],
                        'Jumlah Transaksi': trend_data['No Invoice']
                    })

                    # Pastikan urutan periode mengikuti tahun dan bulan
                    trend_chart_data['Periode'] = pd.Categorical(
                        trend_chart_data['Periode'],
                        categories=periode_order,
                        ordered=True
                    )

                    trend_chart_data = (
                        trend_chart_data
                        .sort_values('Periode')
                        .set_index('Periode')
                    )

                    # Line chart
                    st.line_chart(
                        trend_chart_data,
                        color="#2563EB"
                    )
                    
                    # Dynamic insights for line chart
                    mean_tx = trend_data['No Invoice'].mean()
                    max_tx_row = trend_data.loc[trend_data['No Invoice'].idxmax()]
                    min_tx_row = trend_data.loc[trend_data['No Invoice'].idxmin()]
                    st.markdown(f"""
                    <div style="background-color:#EFF6FF; border:1px solid #BFDBFE; border-left:4px solid #2563EB; padding:12px 16px; border-radius:10px; margin-top:12px; font-size:0.85rem; color:#1E40AF; line-height:1.5;">
                        <strong>Kesimpulan Analisis Tren Bulanan:</strong><br>
                        Aktivitas transaksi bergerak dinamis dengan rata-rata <strong>{mean_tx:.1f} pesanan per bulan</strong>. 
                        Tingkat pesanan tertinggi dicapai pada bulan <strong>{max_tx_row['Periode']}</strong> (mencapai <strong>{max_tx_row['No Invoice']:,} transaksi</strong>). 
                        Sebaliknya, volume pesanan terendah tercatat pada bulan <strong>{min_tx_row['Periode']}</strong> dengan <strong>{min_tx_row['No Invoice']:,} transaksi</strong>.
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.info(" Data waktu tidak terdeteksi dari format nomor invoice.")

            with chart_col2:
                st.write(f" **Top 10 Produk Terlaris ({selected_period})**")
                top_items_filtered = df_filtered_items['Item_List'].value_counts().head(10).sort_values(ascending=True).reset_index()
                top_items_filtered.columns = ['Nama Produk', 'Jumlah Terjual']
                if not top_items_filtered.empty:
                    st.bar_chart(top_items_filtered.set_index('Nama Produk'), color="#10B981")
                    
                    # Dynamic insights for bar chart
                    best_item = top_items_filtered.iloc[0]['Nama Produk']
                    best_item_qty = top_items_filtered.iloc[0]['Jumlah Terjual']
                    second_item = top_items_filtered.iloc[1]['Nama Produk'] if len(top_items_filtered) > 1 else "N/A"
                    second_item_qty = top_items_filtered.iloc[1]['Jumlah Terjual'] if len(top_items_filtered) > 1 else 0
                    st.markdown(f"""
                    <div style="background-color:#ECFDF5; border:1px solid #A7F3D0; border-left:4px solid #10B981; padding:12px 16px; border-radius:10px; margin-top:12px; font-size:0.85rem; color:#065F46; line-height:1.5;">
                        <strong>Kesimpulan Analisis Produk Terlaris ({selected_period}):</strong><br>
                        Komponen produk <strong>{best_item}</strong> mendominasi penjualan pada periode <strong>{selected_period}</strong> dengan total <strong>{best_item_qty:,} kali transaksi</strong>, disusul oleh <strong>{second_item}</strong> sebanyak <strong>{second_item_qty:,} kali transaksi</strong>.
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.info("Tidak ada data produk terlaris.")
                
                with st.expander(f" Lihat Seluruh Variasi Produk Terlaris ({selected_period})"):
                    total_filtered_inv = df_filtered['No Invoice'].nunique()
                    st.markdown(f"""
                    <div style="background-color:#F8FAFC; border:1px dashed #CBD5E1; padding:10px; border-radius:8px; margin-bottom:12px; font-size:0.82rem; color:#475569;">
                        <strong>Keterangan Tabel ({selected_period}):</strong><br>
                        • <strong>Jumlah Terjual:</strong> Total kemunculan produk tersebut di transaksi periode terpilih ({total_filtered_inv:,} invoice).<br>
                        • <strong>Support (%):</strong> Persentase seberapa sering produk muncul dibanding total transaksi periode terpilih.
                    </div>
                    """, unsafe_allow_html=True)
                    all_items_filtered = df_filtered_items['Item_List'].value_counts().reset_index()
                    all_items_filtered.columns = ['Nama Produk', 'Jumlah Terjual']
                    all_items_filtered['Support (%)'] = (all_items_filtered['Jumlah Terjual'] / total_filtered_inv) * 100 if total_filtered_inv > 0 else 0.0
                    st.dataframe(
                        all_items_filtered.style.format({
                            "Jumlah Terjual": "{:,}",
                            "Support (%)": "{:.2f}%"
                        }).background_gradient(cmap="Greens", subset=["Jumlah Terjual"]),
                        use_container_width=True,
                        hide_index=True
                    )
            


            # --- FITUR ANALISIS FP-GROWTH PERIODIK DI DASHBOARD ---
            st.markdown("""
            <div class="crisp-section" style="border-left-color: #3B82F6; margin-top: 1.5rem;">
                <h3 style="margin-bottom: 4px; color: #1E293B;"> Analisis Pola FP-Growth Berdasarkan Periode Waktu</h3>
                <p style="color:#64748B; margin: 0; font-size:0.9rem;">
                    Aturan asosiasi produk dan rekomendasi produksi untuk periode transaksi tertentu. Parameter pemodelan (Support, Confidence, dan Delimiter) tersinkronisasi otomatis langsung dengan panel pengaturan di sidebar sebelah kiri.
                </p>
            </div>
            """, unsafe_allow_html=True)

            # Parameter status badge
            st.markdown(f"""
            <div style="background-color:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:10px 16px; margin-bottom:16px; font-size:0.84rem; color:#475569; display:flex; flex-wrap:wrap; gap:16px; align-items:center;">
                <div><strong style="color:#1E293B;"> Parameter Sidebar Aktif:</strong></div>
                <div>Min. Support: <span style="background:#EFF6FF; color:#2563EB; font-weight:600; padding:2px 8px; border-radius:6px;">{min_support:.3f} ({min_support*100:.1f}%)</span></div>
                <div>Min. Confidence: <span style="background:#ECFDF5; color:#059669; font-weight:600; padding:2px 8px; border-radius:6px;">{min_confidence:.2f} ({min_confidence*100:.0f}%)</span></div>
                <div>Pemisah Item: <span style="background:#FDF2F8; color:#DB2777; font-weight:600; padding:2px 8px; border-radius:6px;">'{selected_delim}'</span></div>
            </div>
            """, unsafe_allow_html=True)

            # Pre-parse dates and periods for all rows in df_raw
            df_dash_fpg = df_raw.copy()
            
            parsed_dates_list = []
            dash_months = []
            dash_years = []
            dash_month_names = {
                1: "Januari", 2: "Februari", 3: "Maret", 4: "April", 5: "Mei", 6: "Juni",
                7: "Juli", 8: "Agustus", 9: "September", 10: "Oktober", 11: "November", 12: "Desember"
            }
            
            for idx, row in df_dash_fpg.iterrows():
                dt = extract_row_date(row)
                parsed_dates_list.append(dt)
                if dt is not None:
                    dash_months.append(dt.month)
                    dash_years.append(dt.year)
                else:
                    m_inv, y_inv = parse_invoice_date(str(row.get('No Invoice', '')))
                    dash_months.append(m_inv)
                    dash_years.append(y_inv)

            df_dash_fpg['Parsed_Date'] = parsed_dates_list
            df_dash_fpg['Bulan_Num'] = dash_months
            df_dash_fpg['Tahun'] = dash_years
            df_dash_fpg['Bulan_Label'] = df_dash_fpg['Bulan_Num'].map(dash_month_names).fillna("Lain-lain")
            df_dash_fpg['Tahun_Label'] = df_dash_fpg['Tahun'].apply(lambda x: f"{int(x)}" if pd.notna(x) and isinstance(x, (int, float)) else "Lain-lain")

            def compute_dash_period_str(r):
                b = r['Bulan_Label']
                t = r['Tahun_Label']
                if b == "Lain-lain" or t == "Lain-lain":
                    return "Tidak Terdeteksi"
                return f"{b} {t}"

            df_dash_fpg['Periode'] = df_dash_fpg.apply(compute_dash_period_str, axis=1)

            # Extract min and max valid dates from dataset
            valid_dates_series = [d for d in parsed_dates_list if d is not None]
            if valid_dates_series:
                dataset_min_date = min(valid_dates_series)
                dataset_max_date = max(valid_dates_series)
            else:
                dataset_min_date = datetime.date(2025, 1, 1)
                dataset_max_date = datetime.date(2025, 12, 31)

            # Extract sorted list of available months
            valid_months_df = df_dash_fpg[(df_dash_fpg['Bulan_Num'].notna()) & (df_dash_fpg['Tahun'].notna()) & (df_dash_fpg['Tahun'] != "Lain-lain")]
            if not valid_months_df.empty:
                sorted_dash_months = valid_months_df.groupby(['Tahun', 'Bulan_Num', 'Periode']).size().reset_index()
                sorted_dash_months = sorted_dash_months.sort_values(by=['Tahun', 'Bulan_Num'])
                available_months_list = sorted_dash_months['Periode'].unique().tolist()
            else:
                available_months_list = [p for p in df_dash_fpg['Periode'].unique() if p != "Tidak Terdeteksi"]

            # Helper function to render FP-Growth results block matching the main FP-Growth page structure
            def display_periodic_fpg_results(df_subset, period_label, key_suffix):
                fpg_data = run_fpgrowth_algorithm(
                    df_subset,
                    delimiter=selected_delim,
                    min_support=min_support,
                    min_confidence=min_confidence
                )
                
                if fpg_data is None:
                    st.error("Terjadi kesalahan saat memproses algoritma FP-Growth untuk periode ini.")
                    return

                p_rules = fpg_data['rules_df']
                p_itemsets = fpg_data['frequent_itemsets']
                p_total = fpg_data['total_uniques']
                p_multi = fpg_data['multi_uniques']
                p_single = fpg_data['single_uniques']
                p_var = fpg_data['total_variations']
                p_final_data = fpg_data.get('final_data', pd.DataFrame())

                # Step 1: Preparation Summary Metrics Cards (Matching Analisis FP-Growth)
                st.markdown('<div class="crisp-section" style="border-left-color: #10B981; margin-top: 1rem;">'
                            '<h3> Data Preparation & Data Transformation</h3>'
                            f'<p style="color:#64748B; margin: 4px 0 0 0; font-size:0.9rem;">Ringkasan transformasi data transaksi untuk periode: <strong>{period_label}</strong>.</p></div>', unsafe_allow_html=True)
                
                s_col1, s_col2, s_col3, s_col4 = st.columns(4)
                with s_col1:
                    st.markdown(f"""
                    <div class="metrics-card">
                        <h4 style="color:#475569;margin-bottom:2px;font-size:0.85rem;font-weight:600;">Total Transaksi Unik</h4>
                        <p style="font-size:1.8rem;font-weight:800;color:#1E3A8A;margin:0;">{p_total:,}</p>
                    </div>
                    """, unsafe_allow_html=True)
                with s_col2:
                    st.markdown(f"""
                    <div class="metrics-card">
                        <h4 style="color:#475569;margin-bottom:2px;font-size:0.85rem;font-weight:600;">Satu Jenis Item</h4>
                        <p style="font-size:1.8rem;font-weight:800;color:#EA580C;margin:0;">{p_single:,}</p>
                        <span style="font-size:0.75rem;color:#94A3B8;">(Diabaikan dalam kombinasi)</span>
                    </div>
                    """, unsafe_allow_html=True)
                with s_col3:
                    pct_multi_val = (p_multi / p_total * 100) if p_total > 0 else 0
                    st.markdown(f"""
                    <div class="metrics-card">
                        <h4 style="color:#475569;margin-bottom:2px;font-size:0.85rem;font-weight:600;">Multiproduk (Dianalisis)</h4>
                        <p style="font-size:1.8rem;font-weight:800;color:#16A34A;margin:0;">{p_multi:,}</p>
                        <span style="font-size:0.75rem;color:#94A3B8;">({pct_multi_val:.1f}% dari total data)</span>
                    </div>
                    """, unsafe_allow_html=True)
                with s_col4:
                    st.markdown(f"""
                    <div class="metrics-card">
                        <h4 style="color:#475569;margin-bottom:2px;font-size:0.85rem;font-weight:600;">Variasi Produk</h4>
                        <p style="font-size:1.8rem;font-weight:800;color:#8B5CF6;margin:0;">{p_var:,}</p>
                        <span style="font-size:0.75rem;color:#94A3B8;">Jenis Item Unik</span>
                    </div>
                    """, unsafe_allow_html=True)

                if not p_final_data.empty:
                    with st.expander(f" Pratinjau Teknis: Matriks Boolean One-Hot Encoding ({period_label})"):
                        st.markdown("""
                        <div style="background-color:#FFFFFF; border:1px solid #E2E8F0; padding:12px 16px; border-radius:10px; margin-bottom:15px; font-size:0.85rem; color:#475569; line-height:1.5;">
                             <strong>Informasi Pendukung Teknis:</strong><br>
                            Sebelum algoritma <strong>FP-Growth</strong> menganalisis kombinasi produk, sistem mengubah transaksi periode ini menjadi matriks biner untuk komputasi relasi yang cepat dan akurat.
                        </div>
                        """, unsafe_allow_html=True)
                        st.dataframe(p_final_data.head(5), use_container_width=True)
                        st.caption(f"Dimensi matriks biner periode ini: {p_final_data.shape[0]} transaksi × {p_final_data.shape[1] - 1} item.")

                # PDF Export Block (Matching Analisis FP-Growth)
                st.markdown('<div style="background-color:#F0FDF4; border:1px solid #BBF7D0; padding:1rem; border-radius:10px; margin-top:1.2rem; margin-bottom:1rem; display:flex; justify-content:space-between; align-items:center;">'
                            f'<div><strong style="color:#166534;"> Simpan Hasil Pemodelan Periode: {period_label}</strong><br>'
                            '<span style="font-size:0.85rem; color:#14532D;">Unduh dokumen analisis lengkap berisi produk signifikan, frekuensi produk, support, confidence, dan rekomendasi produksi.</span></div>'
                            '</div>', unsafe_allow_html=True)

                p_report_pdf = generate_report_pdf(
                    df_subset,
                    total_uniques=p_total,
                    single_uniques=p_single,
                    multi_uniques=p_multi,
                    rules_df=p_rules,
                    frequent_itemsets=p_itemsets,
                    min_support=min_support,
                    min_confidence=min_confidence,
                    total_variations=p_var,
                    selected_period=f"Dashboard ({period_label})"
                )
                clean_fn = "".join(c if c.isalnum() else "_" for c in period_label)
                st.download_button(
                    label=f" Simpan Dokumen Analisis Pola Transaksi (.pdf)",
                    data=p_report_pdf,
                    file_name=f"Laporan_Hasil_Analisis_Pola_FP_Growth_Dashboard_{clean_fn}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key=f"dl_pdf_{key_suffix}",
                    help=f"Klik untuk mengunduh dokumen laporan PDF resmi analisis periode {period_label}."
                )

                # The 3 Primary Subtabs matching Analisis FP-Growth structure exactly
                tab_summary, tab_frequent, tab_planning = st.tabs([
                    " Produk Signifikan",
                    " Frekuensi Produk & Kombinasi Terlaris",
                    " Rekomendasi Perencanaan Produksi"
                ])

                # SUBTAB 1: Produk Signifikan
                with tab_summary:
                    st.subheader(f"Aturan Asosiasi Penjualan (Produk Signifikan) - {period_label}")
                    
                    if len(p_rules) == 0:
                        st.markdown(f"""
                        <div style="background-color: #FEF3C7; border-left: 4px solid #D97706; padding: 16px; border-radius: 10px; margin-bottom: 20px;">
                            <strong style="color: #92400E; font-size: 1.05rem; display: block; margin-bottom: 8px;"> Tidak ditemukan kombinasi produk pada periode {period_label}.</strong>
                            <strong style="color: #B45309; font-size: 0.92rem; display: block; margin-bottom: 4px;">Kemungkinan penyebab:</strong>
                            <ul style="margin: 0 0 12px 0; padding-left: 20px; font-size: 0.88rem; color: #B45309; line-height: 1.5;">
                                <li>Nilai minimum support terlalu tinggi ({min_support*100:.1f}%).</li>
                                <li>Nilai minimum confidence terlalu tinggi ({min_confidence*100:.0f}%).</li>
                                <li>Data transaksi pada periode ini tidak memiliki pola kombinasi yang memenuhi parameter tersebut.</li>
                            </ul>
                            <strong style="color: #B45309; font-size: 0.92rem; display: block; margin-bottom: 4px;">Saran:</strong>
                            <span style="font-size: 0.88rem; color: #92400E;">Turunkan nilai support atau confidence pada panel sidebar sebelah kiri untuk mendeteksi pola yang lebih luas.</span>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        # Best rule (highest lift)
                        best_rule = p_rules.sort_values(by=['lift', 'confidence', 'support'], ascending=[False, False, False]).iloc[0]
                        ant_best = ", ".join(sorted(list(best_rule['antecedents']))) if isinstance(best_rule['antecedents'], (set, frozenset, list)) else str(best_rule['antecedents'])
                        con_best = ", ".join(sorted(list(best_rule['consequents']))) if isinstance(best_rule['consequents'], (set, frozenset, list)) else str(best_rule['consequents'])
                        conf_best = best_rule['confidence'] * 100
                        lift_best = best_rule['lift']

                        st.markdown(f"""
                        <div style="background-color:#EFF6FF; border:1px solid #BFDBFE; border-left:4px solid #2563EB; padding:16px; border-radius:12px; margin-bottom:20px;">
                            <h4 style="color:#1E3A8A; margin-top:0; margin-bottom:8px; font-size:0.95rem; font-weight:700;"> Kesimpulan Analisis Pola Hubungan Produk ({period_label})</h4>
                            <p style="font-size:0.88rem; color:#1E40AF; line-height:1.6; margin-bottom:0;">
                                Berdasarkan hasil analisis FP-Growth pada periode <strong>{period_label}</strong>, ditemukan <strong>{len(p_rules)} pola</strong> pembelian produk yang memiliki hubungan kuat. Pola terkuat menunjukkan bahwa pelanggan yang membeli <strong>{ant_best}</strong> selalu membeli <strong>{con_best}</strong> pada transaksi yang sama (<strong>{conf_best:.2f}%</strong>). Hubungan kedua produk juga sangat kuat (Lift: <strong>{lift_best:.3f}</strong>), sehingga dapat dijadikan acuan dalam perencanaan produksi maupun rekomendasi penjualan.
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

                        # Clean lists for display
                        disp_rules = p_rules.copy()
                        disp_rules['antecedents'] = disp_rules['antecedents'].apply(lambda x: ", ".join(sorted(list(x))) if isinstance(x, (set, frozenset, list)) else str(x))
                        disp_rules['consequents'] = disp_rules['consequents'].apply(lambda x: ", ".join(sorted(list(x))) if isinstance(x, (set, frozenset, list)) else str(x))
                        disp_rules = disp_rules.sort_values(by=['lift', 'confidence', 'support'], ascending=[False, False, False])

                        formatted_rules = disp_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].rename(columns={
                            'antecedents': 'Jika Membeli (Antecedent)',
                            'consequents': 'Maka Juga Membeli (Consequent)',
                            'support': 'Support (%)',
                            'confidence': 'Confidence (%)',
                            'lift': 'Lift (Kekuatan Relasi)'
                        })
                        formatted_rules['Support (%)'] = formatted_rules['Support (%)'] * 100
                        formatted_rules['Confidence (%)'] = formatted_rules['Confidence (%)'] * 100

                        st.dataframe(
                            formatted_rules.style.format({
                                "Support (%)": "{:.2f}%",
                                "Confidence (%)": "{:.2f}%",
                                "Lift (Kekuatan Relasi)": "{:.3f}"
                            }),
                            use_container_width=True
                        )
                        st.info(f" Menampilkan **{len(formatted_rules)}** aturan keterkaitan produk terpilih dengan kriteria kekuatan relasi (Lift) > 1 pada periode **{period_label}**.")

                        st.write("#####  Penjelasan Setiap Pola Hubungan (Baris Tabel di Atas):")
                        search_exp = st.text_input(
                            "Cari Nama Produk pada Penjelasan Pola Hubungan:",
                            "",
                            key=f"search_exp_key_{key_suffix}",
                            help="Ketik nama produk untuk menyaring penjelasan pola hubungan."
                        )

                        filtered_exp_rules = []
                        for idx_r, row_r in disp_rules.reset_index(drop=True).iterrows():
                            ant_list = str(row_r['antecedents'])
                            con_list = str(row_r['consequents'])
                            if search_exp:
                                s_term = search_exp.strip().upper()
                                if s_term not in ant_list.upper() and s_term not in con_list.upper():
                                    continue
                            filtered_exp_rules.append((idx_r, row_r, ant_list, con_list))

                        if len(filtered_exp_rules) == 0:
                            st.info(f" Tidak ditemukan pola hubungan yang cocok dengan kata kunci pencarian: **'{search_exp}'**.")
                        else:
                            for idx_r, row_r, ant_list, con_list in filtered_exp_rules:
                                supp_pct = row_r['support'] * 100
                                conf_pct = row_r['confidence'] * 100
                                freq_val = int(round(row_r['support'] * p_multi)) if p_multi > 0 else 0

                                st.markdown(f"""
                                <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 14px 16px; border-radius: 10px; margin-bottom: 14px;">
                                    <strong style="color: #1E3A8A; font-size: 0.95rem; display: block; margin-bottom: 6px;"> Pola Hubungan #{idx_r+1}</strong>
                                    <div style="font-size: 1.05rem; font-weight: 700; color: #0F766E; margin-bottom: 10px;">
                                        {ant_list} &rarr; {con_list}
                                    </div>
                                    <p style="font-size: 0.88rem; color: #334155; line-height: 1.6; margin: 0;">
                                        artinya <strong>{conf_pct:.2f}%</strong> pelanggan yang membeli <strong>{ant_list}</strong> juga membeli <strong>{con_list}</strong>. Kombinasi ini muncul pada <strong>{freq_val:,} transaksi</strong> (<strong>{supp_pct:.2f}%</strong> dari seluruh transaksi multiproduk periode ini). Hubungan kedua produk sangat kuat, sehingga dapat dijadikan rekomendasi untuk perencanaan produksi maupun penawaran produk secara bersamaan.
                                    </p>
                                </div>
                                """, unsafe_allow_html=True)

                # SUBTAB 2: Frekuensi Produk & Kombinasi Terlaris
                with tab_frequent:
                    st.subheader(f"Frekuensi Transaksi Item ({period_label})")
                    
                    if len(p_itemsets) == 0:
                        st.info("Tidak ada frequent itemsets yang memenuhi kriteria min_support pada periode ini.")
                    else:
                        single_items = p_itemsets[p_itemsets['itemsets'].apply(lambda x: len(x) == 1)].copy()
                        single_items['Item'] = single_items['itemsets'].apply(lambda x: list(x)[0])
                        single_items = single_items.sort_values(by='support', ascending=False)

                        combo_items = p_itemsets[p_itemsets['itemsets'].apply(lambda x: len(x) > 1)].copy()
                        combo_items['Kombinasi Produk'] = combo_items['itemsets'].apply(lambda x: " + ".join(sorted(list(x))) if isinstance(x, (set, frozenset, list)) else str(x))
                        combo_items = combo_items.sort_values(by='support', ascending=False)

                        col_f1, col_f2 = st.columns(2)

                        with col_f1:
                            st.write(" **Produk Tunggal Terpopuler (Sering Dibeli)**")
                            if len(single_items) == 0:
                                st.write("Tidak ada item tunggal di atas ambang batas support.")
                            else:
                                single_items['No.'] = range(1, len(single_items) + 1)
                                single_items['Jumlah Transaksi (Kali)'] = (single_items['support'] * p_multi).round().astype(int)
                                single_items['Persentase Populer (Support)'] = single_items['support'] * 100

                                disp_single_df = single_items[['No.', 'Item', 'Jumlah Transaksi (Kali)', 'Persentase Populer (Support)']].rename(columns={
                                    'Item': 'Nama Produk Tunggal'
                                })

                                st.dataframe(
                                    disp_single_df.style.format({
                                        "Jumlah Transaksi (Kali)": "{:,} kali",
                                        "Persentase Populer (Support)": "{:.2f}%"
                                    }).background_gradient(cmap="Blues", subset=["Jumlah Transaksi (Kali)"]),
                                    use_container_width=True,
                                    hide_index=True
                                )

                        with col_f2:
                            st.write(" **Kombinasi Produk yang Sering Dibeli Bersama**")
                            if len(combo_items) == 0:
                                st.write("Tidak ada kombinasi item (panjang > 1) di atas ambang batas support.")
                            else:
                                combo_items['No.'] = range(1, len(combo_items) + 1)
                                combo_items['Jumlah Transaksi (Kali)'] = (combo_items['support'] * p_multi).round().astype(int)
                                combo_items['Persentase Populer (Support)'] = combo_items['support'] * 100

                                disp_combo_df = combo_items[['No.', 'Kombinasi Produk', 'Jumlah Transaksi (Kali)', 'Persentase Populer (Support)']]

                                st.dataframe(
                                    disp_combo_df.style.format({
                                        "Jumlah Transaksi (Kali)": "{:,} kali",
                                        "Persentase Populer (Support)": "{:.2f}%"
                                    }).background_gradient(cmap="Oranges", subset=["Jumlah Transaksi (Kali)"]),
                                    use_container_width=True,
                                    hide_index=True
                                )

                # SUBTAB 3: Rekomendasi Perencanaan Produksi
                with tab_planning:
                    st.subheader(f" Rekomendasi Kerja Tim Operasional & Jadwal Produksi ({period_label})")
                    st.write(f"Formulasi keputusan perencanaan berdasarkan asosiasi pada periode **{period_label}**. Jika Anda memproduksi jenis barang A (atau sekelompok barang), sangat disarankan secara operasional untuk sekaligus menyusun persiapan atau memproduksi barang B untuk menjaga stok gudang atau efisiensi produksi.")

                    if len(p_rules) == 0:
                        st.markdown(f"""
                        <div style="background-color: #FEF3C7; border-left: 4px solid #D97706; padding: 16px; border-radius: 10px; margin-bottom: 20px;">
                            <strong style="color: #92400E; font-size: 1.05rem; display: block; margin-bottom: 8px;"> Tidak ditemukan kombinasi produk untuk rekomendasi perencanaan pada periode {period_label}.</strong>
                            <strong style="color: #B45309; font-size: 0.92rem; display: block; margin-bottom: 4px;">Kemungkinan penyebab:</strong>
                            <ul style="margin: 0 0 12px 0; padding-left: 20px; font-size: 0.88rem; color: #B45309; line-height: 1.5;">
                                <li>Nilai minimum support terlalu tinggi ({min_support*100:.1f}%).</li>
                                <li>Nilai minimum confidence terlalu tinggi ({min_confidence*100:.0f}%).</li>
                                <li>Data transaksi pada periode ini tidak memiliki pola yang memenuhi parameter tersebut.</li>
                            </ul>
                            <strong style="color: #B45309; font-size: 0.92rem; display: block; margin-bottom: 4px;">Saran:</strong>
                            <span style="font-size: 0.88rem; color: #92400E;">Turunkan nilai support atau confidence pada panel sidebar sebelah kiri untuk mendeteksi rekomendasi yang lebih luas.</span>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        sorted_rules = p_rules.sort_values(by=['lift', 'confidence', 'support'], ascending=[False, False, False]).reset_index(drop=True)
                        search_plan = st.text_input(
                            "Cari Nama Produk pada Rekomendasi Produksi:",
                            "",
                            key=f"search_plan_key_{key_suffix}",
                            help="Ketik nama produk untuk menyaring jadwal rekomendasi produksi."
                        )

                        filtered_plan_rules = []
                        for idx_p, row_p in sorted_rules.iterrows():
                            ant = ", ".join(sorted(list(row_p['antecedents']))) if isinstance(row_p['antecedents'], (set, frozenset, list)) else str(row_p['antecedents'])
                            con = ", ".join(sorted(list(row_p['consequents']))) if isinstance(row_p['consequents'], (set, frozenset, list)) else str(row_p['consequents'])
                            if search_plan:
                                s_term = search_plan.strip().upper()
                                if s_term not in ant.upper() and s_term not in con.upper():
                                    continue
                            filtered_plan_rules.append((idx_p, row_p, ant, con))

                        if len(filtered_plan_rules) == 0:
                            st.info(f" Tidak ditemukan rekomendasi produksi yang cocok dengan kata kunci pencarian: **'{search_plan}'**.")
                        else:
                            for idx_p, row_p, ant, con in filtered_plan_rules:
                                conf_pct = row_p['confidence'] * 100
                                conf_raw = row_p['confidence']
                                lift_val = row_p['lift']
                                sup_pct = row_p['support'] * 100

                                if lift_val >= 10 and (conf_raw >= 0.80 or conf_pct >= 80):
                                    priority_badge = " PRIORITAS UTAMA (SANGAT TINGGI)"
                                    badge_bg = "#DC2626"
                                    badge_color = "#FFFFFF"
                                    border_color = "#DC2626"
                                    card_bg = "#FEF2F2"
                                elif lift_val >= 5 and (conf_raw >= 0.60 or conf_pct >= 60):
                                    priority_badge = " PRIORITAS SEDANG"
                                    badge_bg = "#D97706"
                                    badge_color = "#FFFFFF"
                                    border_color = "#D97706"
                                    card_bg = "#FFFBEB"
                                else:
                                    priority_badge = " PRIORITAS STANDAR"
                                    badge_bg = "#2563EB"
                                    badge_color = "#FFFFFF"
                                    border_color = "#2563EB"
                                    card_bg = "#EFF6FF"

                                st.markdown(f"""
                                <div style="background-color: {card_bg}; border-left: 5px solid {border_color}; border: 1px solid #E2E8F0; padding: 1.1rem 1.25rem; border-radius: 10px; margin-bottom: 1rem;">
                                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 8px; flex-wrap:wrap; gap:8px;">
                                        <h4 style="color:#1E293B; margin: 0; font-size:1rem; font-weight:700;"> PRODUKSI PRIORITAS #{idx_p+1}</h4>
                                        <span style="background-color:{badge_bg}; color:{badge_color}; padding: 3px 10px; border-radius: 16px; font-weight:700; font-size:0.72rem; letter-spacing:0.4px;">
                                            {priority_badge}
                                        </span>
                                    </div>
                                    <p style="margin:2px 0; font-size:1rem; color:#1F2937;">
                                        Apabila merencanakan produksi barang: <strong style="color:#0F766E;">[ {ant} ]</strong>, 
                                        disarankan juga menjadwalkan produksi barang pendukung: <strong style="color:#B45309;">[ {con} ]</strong>.
                                    </p>
                                    <div style="margin-top:10px; display:flex; flex-wrap:wrap; gap:14px; font-size:0.85rem; color:#4B5563; background-color:rgba(255,255,255,0.85); padding:8px 12px; border-radius:8px; border:1px solid rgba(0,0,0,0.04);">
                                        <span> Frekuensi Kemunculan Bersama: <strong>{sup_pct:.2f}%</strong></span>
                                        <span> Kemungkinan Muncul Bersama: <strong>{conf_pct:.2f}%</strong></span>
                                        <span> Kekuatan Hubungan: <strong>{lift_val:.3f}</strong></span>
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)

            # Define the 3 Tabs for Periodic Navigation
            tab_date_range, tab_months_select, tab_all_period = st.tabs([
                "Rentang Tanggal Kalender",
                "Pilihan Bulan Tertentu",
                "Seluruh Transaksi"
            ])

            # TAB 1: Rentang Tanggal Kalender
            with tab_date_range:
                st.markdown("<p style='font-size:0.88rem; color:#475569; margin-bottom:12px;'>Pilih batas tanggal awal dan akhir kalender untuk memfilter data transaksi yang akan dimodelkan:</p>", unsafe_allow_html=True)
                
                # Show detected range badge without crashing min_value/max_value
                st.markdown(f"""
                <div style="background-color:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:8px 12px; margin-bottom:14px; font-size:0.82rem; color:#64748B;">
                    📅 <strong>Rentang Tanggal Terdeteksi pada Data:</strong> {dataset_min_date.strftime('%d/%m/%Y')} s.d. {dataset_max_date.strftime('%d/%m/%Y')}
                </div>
                """, unsafe_allow_html=True)

                c_d1, c_d2 = st.columns(2)
                with c_d1:
                    start_date_input = st.date_input(
                        "Tanggal Awal Transaksi:",
                        value=dataset_min_date,
                        key="dash_start_date",
                        help="Pilih tanggal awal transaksi yang akan dianalisis."
                    )
                with c_d2:
                    end_date_input = st.date_input(
                        "Tanggal Akhir Transaksi:",
                        value=dataset_max_date,
                        key="dash_end_date",
                        help="Pilih tanggal akhir transaksi yang akan dianalisis."
                    )
                    
                if start_date_input > end_date_input:
                    st.error("❌ Tanggal awal tidak boleh lebih besar dari tanggal akhir! Harap sesuaikan pilihan rentang tanggal Anda.")
                else:
                    # Filter based on parsed date, and gracefully fallback to month/year if exact day is unparsed
                    def check_row_date_match(r, s_date, e_date):
                        p_dt = r['Parsed_Date']
                        if p_dt is not None:
                            return s_date <= p_dt <= e_date
                        m_val = r['Bulan_Num']
                        y_val = r['Tahun']
                        if pd.notna(m_val) and pd.notna(y_val) and isinstance(m_val, (int, float)) and isinstance(y_val, (int, float)):
                            try:
                                approx_dt = datetime.date(int(y_val), int(m_val), 1)
                                start_mo = datetime.date(s_date.year, s_date.month, 1)
                                end_mo = datetime.date(e_date.year, e_date.month, 28)
                                return start_mo <= approx_dt <= end_mo
                            except Exception:
                                return False
                        return False

                    df_date_subset = df_dash_fpg[
                        df_dash_fpg.apply(lambda r: check_row_date_match(r, start_date_input, end_date_input), axis=1)
                    ].copy()
                    
                    if df_date_subset.empty:
                        st.warning(f"⚠️ Tidak ada transaksi yang tercatat pada rentang tanggal **{start_date_input.strftime('%d/%m/%Y')}** s.d. **{end_date_input.strftime('%d/%m/%Y')}** di dalam dataset.")
                    else:
                        date_lbl = f"{start_date_input.strftime('%d/%m/%Y')} s.d. {end_date_input.strftime('%d/%m/%Y')}"
                        st.success(f" Terfilter **{df_date_subset['No Invoice'].nunique():,} transaksi unik** ({df_date_subset.shape[0]:,} baris item) pada rentang **{date_lbl}**.")
                        display_periodic_fpg_results(df_date_subset, date_lbl, "date_range")

            # TAB 2: Pilihan Bulan Tertentu
            with tab_months_select:
                st.markdown("<p style='font-size:0.88rem; color:#475569; margin-bottom:12px;'>Pilih satu atau kombinasi beberapa bulan transaksi menggunakan multi-select:</p>", unsafe_allow_html=True)
                
                default_selection = [available_months_list[0]] if available_months_list else []
                selected_months_dash = st.multiselect(
                    "Pilih Bulan Transaksi:",
                    options=available_months_list,
                    default=default_selection,
                    key="dash_selected_months",
                    help="Anda dapat memilih satu atau menggabungkan beberapa bulan sekaligus."
                )
                
                if not selected_months_dash:
                    st.info("ℹ️ Silakan pilih minimal satu bulan transaksi pada daftar di atas.")
                else:
                    df_months_subset = df_dash_fpg[df_dash_fpg['Periode'].isin(selected_months_dash)].copy()
                    if df_months_subset.empty:
                        st.warning(f"⚠️ Tidak ada data transaksi yang ditemukan untuk bulan terpilih.")
                    else:
                        months_lbl = ", ".join(selected_months_dash)
                        st.success(f" Terfilter **{df_months_subset['No Invoice'].nunique():,} transaksi unik** ({df_months_subset.shape[0]:,} baris item) untuk periode: **{months_lbl}**.")
                        display_periodic_fpg_results(df_months_subset, months_lbl, "months_select")

            # TAB 3: Seluruh Transaksi
            with tab_all_period:
                st.markdown("<p style='font-size:0.88rem; color:#475569; margin-bottom:12px;'>Menganalisis seluruh transaksi dalam dataset tanpa filter waktu:</p>", unsafe_allow_html=True)
                st.success(f" Menganalisis **seluruh {total_uniques:,} transaksi unik** " f"({df_raw.shape[0]:,} baris data).")
                display_periodic_fpg_results(df_dash_fpg, "Seluruh Transaksi", "all_tx")

            st.write("---")

        else:
            # Prepare dataframe periods for filtering
            df_temp = df_raw.copy()
            df_temp.columns = df_temp.columns.str.strip()
            df_temp = df_temp[['No Invoice', 'Item']].dropna()
            
            # Extract month & year for period options
            months = []
            years = []
            month_names = {
                1: "Januari", 2: "Februari", 3: "Maret", 4: "April", 5: "Mei", 6: "Juni",
                7: "Juli", 8: "Agustus", 9: "September", 10: "Oktober", 11: "November", 12: "Desember"
            }
            for idx, row in df_temp.iterrows():
                inv = row['No Invoice']
                m, y = parse_invoice_date(inv)
                months.append(m)
                years.append(y)
                
            df_temp['Bulan_Num'] = months
            df_temp['Tahun'] = years
            df_temp['Bulan'] = df_temp['Bulan_Num'].map(month_names).fillna("Lain-lain")
            df_temp['Tahun_Label'] = df_temp['Tahun'].apply(lambda x: f"{int(x)}" if pd.notna(x) and isinstance(x, (int, float)) else "Lain-lain")
            
            def get_period_str(row):
                b = row['Bulan']
                t = row['Tahun_Label']
                if b == "Lain-lain" or t == "Lain-lain":
                    return "Tidak Terdeteksi"
                return f"{b} {t}"
                
            df_temp['Periode'] = df_temp.apply(get_period_str, axis=1)
            
            # Create list of periods
            valid_dates_group = df_temp[(df_temp['Bulan_Num'].notna()) & (df_temp['Tahun'].notna()) & (df_temp['Tahun'] != "Lain-lain")]
            if not valid_dates_group.empty:
                sorted_p_df = valid_dates_group.groupby(['Tahun', 'Bulan_Num', 'Periode']).size().reset_index()
                sorted_p_df = sorted_p_df.sort_values(by=['Tahun', 'Bulan_Num'])
                periods_list = sorted_p_df['Periode'].unique().tolist()
            else:
                periods_list = []
                
            options_periods = ["Semua Bulan"] + periods_list
            if "Tidak Terdeteksi" in df_temp['Periode'].values:
                options_periods.append("Tidak Terdeteksi")
                
            st.markdown('<div class="crisp-section" style="border-left-color: #10B981;">'
                        '<h3> Pemilihan Periode Analisis FP-Growth</h3>'
                        '<p style="color:#64748B; margin: 4px 0 0 0; font-size:0.9rem;">Saring transaksi berdasarkan bulan tertentu sebelum memproses pemodelan pola penjualan dengan algoritma FP-Growth.</p></div>', unsafe_allow_html=True)
            
            selected_period_fpg = st.selectbox(
                "Pilih Periode Bulan untuk Dianalisis (FP-Growth):",
                options_periods,
                index=0,
                help="Pilih periode waktu tertentu atau biarkan 'Semua Bulan' untuk menganalisis data penjualan keseluruhan."
            )
            
            # Filter the input data accordingly
            if selected_period_fpg == "Semua Bulan":
                df_fpg_input = df_raw.copy()
            else:
                # Filter invoices belonging to selected_period_fpg
                matching_invoices = df_temp[df_temp['Periode'] == selected_period_fpg]['No Invoice'].unique()
                df_fpg_input = df_raw[df_raw['No Invoice'].isin(matching_invoices)].copy()
                
            # CRISP-DM Step 1: Data Understanding
            st.markdown('<div class="crisp-section">'
                        '<h3> Data Understanding</h3>'
                        '<p style="color:#64748B; margin: 4px 0 0 0; font-size:0.9rem;">Langkah awal CRISP-DM adalah memahami karakteristik data sebelum dibersihkan dan diproses oleh model.</p></div>', unsafe_allow_html=True)
        
            col_preview, col_properties = st.columns([2, 1])

            with col_preview:
                st.write(f"##### Preview 10 Baris Pertama Data Mentah ({selected_period_fpg})")
                st.dataframe(
                    df_fpg_input.head(10),
                    use_container_width=True,
                    hide_index=True
                )

            with col_properties:
                st.write(f"##### Properti Dataset Mentah ({selected_period_fpg})")
                st.metric("Total Baris Mentah", f"{df_fpg_input.shape[0]:,}")
                st.metric("Total Kolom Mentah", f"{df_fpg_input.shape[1]}")
                
                # Calculate empty data and duplicates for the current subset (df_fpg_input)
                null_count = df_fpg_input.isnull().sum().sum()
                duplicate_count = df_fpg_input.duplicated().sum()
                
                st.metric("Total Sel Kosong (Null)", f"{null_count:,}")
                st.metric("Total Baris Duplikat", f"{duplicate_count:,}")
                
                st.write("**Nama-Nama Kolom:**")
                st.code(", ".join(list(df_fpg_input.columns)), language="text")
            
            # Analysis trigger form
            st.write("---")
            st.write("### Konfirmasi Pelaksanaan Pemodelan")
            st.write(f"Pengujian penjualan menggunakan algoritma FP-growth dengan parameter terpilih pada periode **{selected_period_fpg}**:")
        
            fpg_delim, fpg_err = render_delimiter_selector(
                "fpg_delim",
                "Tentukan simbol/karakter yang digunakan untuk memisahkan beberapa produk dalam satu sel invoice sebelum analisis."
            )
        
            if fpg_err:
                st.error(fpg_err)
            
            clean_delimiter = fpg_delim
        
            # Grid buttons
            btn_col1, btn_col2, _ = st.columns([1, 1, 3])
            with btn_col1:
                if st.button("Mulai Analisis Pola", type="primary", use_container_width=True):
                    if fpg_err:
                        st.error(" Harap sesuaikan/perbaiki karakter pemisah terlebih dahulu sebelum memulai analisis!")
                    else:
                        st.session_state.analysis_started = True
                        st.toast("Memulai analisis data...")
                
            with btn_col2:
                if st.button("Batalkan Analisis", type="secondary", use_container_width=True):
                    st.session_state.analysis_started = False
                    st.session_state.raw_data = None
                    st.rerun()

            # If analysis started
            if st.session_state.analysis_started:
                if fpg_err:
                    st.error(fpg_err)
                    st.session_state.analysis_started = False
                    st.stop()
                
                # Data Preparation & Selection
                df = df_fpg_input.copy()
                df.columns = df.columns.str.strip()
            
                # Validation
                if 'No Invoice' not in df.columns or 'Item' not in df.columns:
                    st.error("Kolom 'No Invoice' atau 'Item' tidak ditemukan dalam berkas! Harap periksa format header dataset Anda.")
                    st.session_state.analysis_started = False
                    st.stop()
                else:
                    df_clean = df[['No Invoice', 'Item']].dropna()
                    df_clean['No Invoice'] = df_clean['No Invoice'].astype(str).str.strip()
                    df_clean['Item'] = df_clean['Item'].astype(str).str.strip().str.upper()
                
                    # Check if the chosen delimiter actually exists in the 'Item' column
                    has_delimiter = df_clean['Item'].str.contains(clean_delimiter, regex=False).any()
                
                    if not has_delimiter:
                        potential_delims = ['+', ',', ';', '·', '/', '|']
                        found_alt = [d for d in potential_delims if d != clean_delimiter and df_clean['Item'].str.contains(d, regex=False).any()]
                    
                        suggestion_msg = ""
                        if found_alt:
                            suggestion_msg = f" Terdeteksi karakter pemisah lain pada dataset Anda: **'{', '.join(found_alt)}'**."
                        
                        st.error(
                            f" Karakter pemisah '**{clean_delimiter}**' tidak ditemukan dalam kolom 'Item' pada dataset/periode **{selected_period_fpg}**!{suggestion_msg} "
                            f"Proses analisis FP-Growth tidak dapat dijalankan. Silakan periksa dan sesuaikan karakter pemisah dengan data invoice Anda."
                        )
                        st.session_state.analysis_started = False
                        st.stop()
                
                    with st.spinner("Sedang memproses pembersihan data dan melatih model..."):
                        # 2. Explode items using configured delimiter (e.g. "+" or ",")
                        df_clean['Item'] = df_clean['Item'].str.split(clean_delimiter, regex=False)
                        df_exploded = df_clean.explode('Item')
                        df_exploded['Item'] = df_exploded['Item'].astype(str).str.strip()
                    
                        # Clean empty or invalid items
                        df_exploded = df_exploded[(df_exploded['Item'] != '') & (df_exploded['Item'].str.upper() != 'NAN')]
                    
                        # Remove duplicate items within the same invoice
                        df_exploded = df_exploded.drop_duplicates(subset=['No Invoice', 'Item'])
                    
                        # 3. Accurately identify multi-item vs single-item transactions by grouping on No Invoice
                        invoice_item_counts = df_exploded.groupby('No Invoice')['Item'].nunique()
                    
                        multi_invoices = invoice_item_counts[invoice_item_counts > 1].index
                        single_invoices = invoice_item_counts[invoice_item_counts == 1].index
                    
                        total_uniques = len(invoice_item_counts)
                        multi_uniques = len(multi_invoices)
                        single_uniques = len(single_invoices)
                    
                        # Filter multi-item transactions for FP-growth analysis
                        df_multi = df_exploded[df_exploded['No Invoice'].isin(multi_invoices)].copy()
                        total_variations = df_multi['Item'].nunique() if len(df_multi) > 0 else 0
                    
                        # Data Transformation (One-hot encoding)
                        frequent_itemsets = pd.DataFrame()
                        rules_df = pd.DataFrame()
                    
                        if multi_uniques > 0:
                            normalized_data = df_multi.groupby('No Invoice')['Item'].apply(list).reset_index()
                        
                            mlb = MultiLabelBinarizer()
                            encoded = mlb.fit_transform(normalized_data['Item'])
                            encoded_df = pd.DataFrame(encoded, columns=mlb.classes_)
                            final_data = pd.concat([normalized_data[['No Invoice']], encoded_df], axis=1)
                        
                            # Modeling: Running FP-growth
                            X = final_data.drop(columns=['No Invoice']).astype(bool)
                            frequent_itemsets = fpgrowth(X, min_support=min_support, use_colnames=True)
                        
                            # Generation of Association Rules
                            if len(frequent_itemsets) > 0:
                                try:
                                    raw_rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
                                
                                    if len(raw_rules) > 0:
                                        # Ensure numeric conversion for core metrics
                                        for col in ['support', 'confidence', 'lift']:
                                            if col in raw_rules.columns:
                                                raw_rules[col] = pd.to_numeric(raw_rules[col], errors='coerce')
                                    
                                        # Replace infinity values with NaN so dropna handles them safely
                                        raw_rules = raw_rules.replace([np.inf, -np.inf], np.nan)
                                    
                                        # Drop rows with NaN in essential rule evaluation metrics or item sets
                                        raw_rules = raw_rules.dropna(subset=['support', 'confidence', 'lift', 'antecedents', 'consequents'])
                                    
                                        # Keep rules where antecedent and consequent are non-empty
                                        raw_rules = raw_rules[raw_rules['antecedents'].apply(lambda x: len(x) > 0 if isinstance(x, (set, frozenset, list)) else False)]
                                        raw_rules = raw_rules[raw_rules['consequents'].apply(lambda x: len(x) > 0 if isinstance(x, (set, frozenset)) else False)]
                                    
                                        # Filter rules with Lift > 1 (positive correlation)
                                        rules_df = raw_rules[raw_rules['lift'] > 1].copy()
                                    
                                        # Sort explicitly by Lift (highest), Confidence (highest), Support (highest)
                                        rules_df = rules_df.sort_values(
                                            by=['lift', 'confidence', 'support'],
                                            ascending=[False, False, False]
                                        ).reset_index(drop=True)
                                except Exception as ve:
                                    rules_df = pd.DataFrame()
                        else:
                            final_data = pd.DataFrame()

                        # Save results to session_state so Dashboard displays latest user-configured model
                        st.session_state.fpg_results = {
                            'rules_df': rules_df,
                            'frequent_itemsets': frequent_itemsets,
                            'total_uniques': total_uniques,
                            'multi_uniques': multi_uniques,
                            'single_uniques': single_uniques,
                            'total_variations': total_variations,
                            'period': selected_period_fpg
                        }
                            
                        # Show crisp preparation step
                        st.markdown('<div class="crisp-section" style="border-left-color: #10B981;">'
                                    '<h3> Data Preparation & Data Transformation</h3>'
                                    '<p style="color:#64748B; margin: 4px 0 0 0; font-size:0.9rem;">Proses otomatis yang diterapkan agar data bersih dan dapat dipetakan ke dalam model.</p></div>', unsafe_allow_html=True)
                    
                        s_col1, s_col2, s_col3, s_col4 = st.columns(4)
                        with s_col1:
                            st.markdown(f"""
                            <div class="metrics-card">
                                <h4 style="color:#475569;margin-bottom:2px;font-size:0.85rem;font-weight:600;">Total Transaksi Unik</h4>
                                <p style="font-size:1.8rem;font-weight:800;color:#1E3A8A;margin:0;">{total_uniques:,}</p>
                            </div>
                            """, unsafe_allow_html=True)
                        with s_col2:
                            st.markdown(f"""
                            <div class="metrics-card">
                                <h4 style="color:#475569;margin-bottom:2px;font-size:0.85rem;font-weight:600;">Satu Jenis Item</h4>
                                <p style="font-size:1.8rem;font-weight:800;color:#EA580C;margin:0;">{single_uniques:,}</p>
                                <span style="font-size:0.75rem;color:#94A3B8;">(Diabaikan dalam kombinasi)</span>
                            </div>
                            """, unsafe_allow_html=True)
                        with s_col3:
                            st.markdown(f"""
                            <div class="metrics-card">
                                <h4 style="color:#475569;margin-bottom:2px;font-size:0.85rem;font-weight:600;">Multiproduk (Dianalisis)</h4>
                                <p style="font-size:1.8rem;font-weight:800;color:#16A34A;margin:0;">{multi_uniques:,}</p>
                                <span style="font-size:0.75rem;color:#94A3B8;">({(multi_uniques/total_uniques*100):.1f}% dari total data)</span>
                            </div>
                            """, unsafe_allow_html=True)
                        with s_col4:
                            st.markdown(f"""
                            <div class="metrics-card">
                                <h4 style="color:#475569;margin-bottom:2px;font-size:0.85rem;font-weight:600;">Variasi Produk</h4>
                                <p style="font-size:1.8rem;font-weight:800;color:#8B5CF6;margin:0;">{total_variations:,}</p>
                                <span style="font-size:0.75rem;color:#94A3B8;">Jenis Item Unik</span>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        st.write("")
                        with st.expander(" Pratinjau Teknis: Bagaimana Mesin Membaca Data Anda? (Matriks Boolean One-Hot Encoding)"):
                            st.markdown("""
                            <div style="background-color:#FFFFFF; border:1px solid #E2E8F0; padding:12px 16px; border-radius:10px; margin-bottom:15px; font-size:0.85rem; color:#475569; line-height:1.5;">
                                 <strong>Informasi Pendukung Teknis:</strong><br>
                                Sebelum algoritma <strong>FP-Growth</strong> menganalisis kombinasi produk, sistem secara otomatis mengubah tabel transaksi menjadi tabel centang biner (Matriks Satu Biner). 
                                • Jika suatu transaksi memuat nama produk terkait, maka kolom tersebut ditandai dengan nilai <code>1</code> (atau <code>True</code>).<br>
                                • Jika produk tersebut tidak dibeli dalam transaksi terkait, maka kolom bernilai <code>0</code> (atau <code>False</code>).<br>
                                Ini adalah langkah baku (standard) dalam Data Science agar sistem dapat melakukan perhitungan korelasi dan keterkaitan produk dengan sangat cepat dan akurat!
                            </div>
                            """, unsafe_allow_html=True)
                            st.dataframe(final_data.head(5), use_container_width=True)
                            st.caption(f"Dimensi matriks biner untuk input FP-Growth: {final_data.shape[0]} × {final_data.shape[1] - 1} item.")
                    
                        # CRISP-DM Step 4: Modeling & Evaluation Results
                        st.markdown('---')
                        st.write("###  Hasil Modeling & Analisis Transaksi")
                    
                        # Generate text report of the FP-growth analysis
                        report_pdf = generate_report_pdf(df_fpg_input, total_uniques, single_uniques, multi_uniques, rules_df, frequent_itemsets, min_support, min_confidence, total_variations=total_variations, selected_period=selected_period_fpg)
                    
                        st.markdown('<div style="background-color:#F0FDF4; border:1px solid #BBF7D0; padding:1rem; border-radius:10px; margin-top:1rem; margin-bottom:1rem; display:flex; justify-content:space-between; align-items:center;">'
                                    '<div><strong style="color:#166534;"> Simpan Hasil Pemodelan</strong><br>'
                                    '<span style="font-size:0.85rem; color:#14532D;">Unduh dokumen analisis lengkap berisi produk signifikan, total produk dibeli, besaran support, dan akurasi pola.</span></div>'
                                    '</div>', unsafe_allow_html=True)
                    
                        st.download_button(
                            label=" Simpan Dokumen Analisis Pola Transaksi (.pdf)",
                            data=report_pdf,
                            file_name=f"Laporan_Hasil_Analisis_Pola_FP_Growth_{selected_period_fpg.replace(' ', '_')}.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                            help="Klik untuk mengunduh dokumen laporan PDF resmi berisi parameter model, frekuensi produk tunggal & kombinasi, serta aturan asosiasi lengkap."
                        )
                    
                        tab_summary, tab_frequent, tab_planning = st.tabs([
                            " Produk Signifikan",
                            " Frekuensi Produk & Kombinasi Terlaris",
                            " Rekomendasi Perencanaan Produksi"
                        ])
                    
                        with tab_summary:
                            st.subheader("Aturan Asosiasi Penjualan (Produk Signifikan)")
                        
                            if len(rules_df) == 0:
                                st.markdown("""
                                <div style="background-color: #FEF3C7; border-left: 4px solid #D97706; padding: 16px; border-radius: 10px; margin-bottom: 20px;">
                                    <strong style="color: #92400E; font-size: 1.05rem; display: block; margin-bottom: 8px;"> Tidak ditemukan kombinasi produk.</strong>
                                    <strong style="color: #B45309; font-size: 0.92rem; display: block; margin-bottom: 4px;">Kemungkinan penyebab:</strong>
                                    <ul style="margin: 0 0 12px 0; padding-left: 20px; font-size: 0.88rem; color: #B45309; line-height: 1.5;">
                                        <li>Nilai minimum support terlalu tinggi.</li>
                                        <li>Nilai minimum confidence terlalu tinggi.</li>
                                        <li>Data transaksi tidak memiliki pola yang memenuhi parameter tersebut.</li>
                                    </ul>
                                    <strong style="color: #B45309; font-size: 0.92rem; display: block; margin-bottom: 4px;">Saran:</strong>
                                    <span style="font-size: 0.88rem; color: #92400E;">Turunkan nilai support atau confidence, kemudian jalankan analisis kembali.</span>
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                # Best rule (highest lift)
                                best_rule = rules_df.sort_values(by=['lift', 'confidence', 'support'], ascending=[False, False, False]).iloc[0]
                                ant_best = ", ".join(sorted(list(best_rule['antecedents']))) if isinstance(best_rule['antecedents'], (set, frozenset, list)) else str(best_rule['antecedents'])
                                con_best = ", ".join(sorted(list(best_rule['consequents']))) if isinstance(best_rule['consequents'], (set, frozenset, list)) else str(best_rule['consequents'])
                                conf_best = best_rule['confidence'] * 100
                                lift_best = best_rule['lift']
                            
                                st.markdown(f"""
                                <div style="background-color:#EFF6FF; border:1px solid #BFDBFE; border-left:4px solid #2563EB; padding:16px; border-radius:12px; margin-bottom:20px;">
                                    <h4 style="color:#1E3A8A; margin-top:0; margin-bottom:8px; font-size:0.95rem; font-weight:700;"> Kesimpulan Analisis Pola Hubungan Produk</h4>
                                    <p style="font-size:0.88rem; color:#1E40AF; line-height:1.6; margin-bottom:0;">
                                        Berdasarkan hasil analisis FP-Growth, ditemukan <strong>{len(rules_df)} pola</strong> pembelian produk yang memiliki hubungan kuat. Pola terkuat menunjukkan bahwa pelanggan yang membeli <strong>{ant_best}</strong> selalu membeli <strong>{con_best}</strong> pada transaksi yang sama (<strong>{conf_best:.2f}%</strong>). Hubungan kedua produk juga sangat kuat, sehingga dapat dijadikan acuan dalam perencanaan produksi maupun rekomendasi penjualan.
                                    </p>
                                </div>
                                """, unsafe_allow_html=True)
                            
                                # Clean lists for display
                                disp_rules = rules_df.copy()
                                disp_rules['antecedents'] = disp_rules['antecedents'].apply(lambda x: ", ".join(sorted(list(x))) if isinstance(x, (set, frozenset, list)) else str(x))
                                disp_rules['consequents'] = disp_rules['consequents'].apply(lambda x: ", ".join(sorted(list(x))) if isinstance(x, (set, frozenset, list)) else str(x))
                            
                                # Sort explicitly
                                disp_rules = disp_rules.sort_values(
                                    by=['lift', 'confidence', 'support'],
                                    ascending=[False, False, False]
                                )
                            
                                # Format columns
                                formatted_rules = disp_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].rename(columns={
                                    'antecedents': 'Jika Membeli (Antecedent)',
                                    'consequents': 'Maka Juga Membeli (Consequent)',
                                    'support': 'Support (%)',
                                    'confidence': 'Confidence (%)',
                                    'lift': 'Lift (Kekuatan Relasi)'
                                })
                                # Turn scales into percentage for readability
                                formatted_rules['Support (%)'] = formatted_rules['Support (%)'] * 100
                                formatted_rules['Confidence (%)'] = formatted_rules['Confidence (%)'] * 100
                            
                                st.dataframe(
                                    formatted_rules.style.format({
                                        "Support (%)": "{:.2f}%",
                                        "Confidence (%)": "{:.2f}%",
                                        "Lift (Kekuatan Relasi)": "{:.3f}"
                                    }),
                                    use_container_width=True
                                )
                                st.info(f" Menampilkan **{len(formatted_rules)}** aturan keterkaitan produk terpilih dengan kriteria kekuatan relasi (Lift) > 1.")
                            
                                st.write("#####  Penjelasan Setiap Pola Hubungan (Baris Tabel di Atas):")
                                search_exp = st.text_input("Cari Nama Produk pada Penjelasan Pola Hubungan:", "", key="search_exp_key", help="Ketik nama produk untuk menyaring penjelasan pola hubungan.")
                            
                                filtered_exp_rules = []
                                for idx, row in disp_rules.reset_index(drop=True).iterrows():
                                    ant_list = str(row['antecedents'])
                                    con_list = str(row['consequents'])
                                    if search_exp:
                                        s_term = search_exp.strip().upper()
                                        if s_term not in ant_list.upper() and s_term not in con_list.upper():
                                            continue
                                    filtered_exp_rules.append((idx, row, ant_list, con_list))
                                
                                if len(filtered_exp_rules) == 0:
                                    st.info(f" Tidak ditemukan pola hubungan yang cocok dengan kata kunci pencarian: **'{search_exp}'**.")
                                else:
                                    for idx, row, ant_list, con_list in filtered_exp_rules:
                                        supp_pct = row['support'] * 100
                                        conf_pct = row['confidence'] * 100
                                        lift_val = row['lift']
                                    
                                        # Estimate frequency of occurrence
                                        freq_val = int(round(row['support'] * multi_uniques))
                                    
                                        st.markdown(f"""
                                        <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 14px 16px; border-radius: 10px; margin-bottom: 14px;">
                                            <strong style="color: #1E3A8A; font-size: 0.95rem; display: block; margin-bottom: 6px;"> Pola Hubungan #{idx+1}</strong>
                                            <div style="font-size: 1.05rem; font-weight: 700; color: #0F766E; margin-bottom: 10px;">
                                                {ant_list} &rarr; {con_list}
                                            </div>
                                            <p style="font-size: 0.88rem; color: #334155; line-height: 1.6; margin: 0;">
                                                artinya <strong>{conf_pct:.2f}%</strong> pelanggan yang membeli <strong>{ant_list}</strong> juga membeli <strong>{con_list}</strong>. Kombinasi ini muncul pada <strong>{freq_val:,} transaksi</strong> (<strong>{supp_pct:.2f}%</strong> dari seluruh transaksi multiproduk). Hubungan kedua produk sangat kuat, sehingga dapat dijadikan rekomendasi untuk perencanaan produksi maupun penawaran produk secara bersamaan.
                                            </p>
                                        </div>
                                        """, unsafe_allow_html=True)
                            
                        with tab_frequent:
                            st.subheader("Frekuensi Transaksi Item")
                        
                            if len(frequent_itemsets) == 0:
                                st.info("Tidak ada frequent itemsets yang memenuhi kriteria min_support.")
                            else:
                                # Divide single items vs combination items
                                single_items = frequent_itemsets[frequent_itemsets['itemsets'].apply(lambda x: len(x) == 1)].copy()
                                single_items['Item'] = single_items['itemsets'].apply(lambda x: list(x)[0])
                                single_items = single_items.sort_values(by='support', ascending=False)
                            
                                combo_items = frequent_itemsets[frequent_itemsets['itemsets'].apply(lambda x: len(x) > 1)].copy()
                                combo_items['Kombinasi Produk'] = combo_items['itemsets'].apply(lambda x: " + ".join(sorted(list(x))) if isinstance(x, (set, frozenset, list)) else str(x))
                                combo_items = combo_items.sort_values(by='support', ascending=False)
                            
                                col_f1, col_f2 = st.columns(2)
                            
                                with col_f1:
                                    st.write(" **Produk Tunggal Terpopuler (Sering Dibeli)**")
                                    if len(single_items) == 0:
                                        st.write("Tidak ada item tunggal di atas ambang batas support.")
                                    else:
                                        single_items['No.'] = range(1, len(single_items) + 1)
                                        single_items['Jumlah Transaksi (Kali)'] = (single_items['support'] * multi_uniques).round().astype(int)
                                        single_items['Persentase Populer (Support)'] = single_items['support'] * 100
                                    
                                        # Format display
                                        disp_single_df = single_items[['No.', 'Item', 'Jumlah Transaksi (Kali)', 'Persentase Populer (Support)']].rename(columns={
                                            'Item': 'Nama Produk Tunggal'
                                        })
                                    
                                        st.dataframe(
                                            disp_single_df.style.format({
                                                "Jumlah Transaksi (Kali)": "{:,} kali",
                                                "Persentase Populer (Support)": "{:.2f}%"
                                            }).background_gradient(cmap="Blues", subset=["Jumlah Transaksi (Kali)"]),
                                            use_container_width=True,
                                            hide_index=True
                                        )
                                    
                                with col_f2:
                                    st.write(" **Kombinasi Produk yang Sering Dibeli Bersama**")
                                    if len(combo_items) == 0:
                                        st.write("Tidak ada kombinasi item (panjang > 1) di atas ambang batas support.")
                                    else:
                                        combo_items['No.'] = range(1, len(combo_items) + 1)
                                        combo_items['Jumlah Transaksi (Kali)'] = (combo_items['support'] * multi_uniques).round().astype(int)
                                        combo_items['Persentase Populer (Support)'] = combo_items['support'] * 100
                                    
                                        # Format display
                                        disp_combo_df = combo_items[['No.', 'Kombinasi Produk', 'Jumlah Transaksi (Kali)', 'Persentase Populer (Support)']]
                                    
                                        st.dataframe(
                                            disp_combo_df.style.format({
                                                "Jumlah Transaksi (Kali)": "{:,} kali",
                                                "Persentase Populer (Support)": "{:.2f}%"
                                            }).background_gradient(cmap="Oranges", subset=["Jumlah Transaksi (Kali)"]),
                                            use_container_width=True,
                                            hide_index=True
                                        )
                                    
                        with tab_planning:
                            st.subheader(" Rekomendasi Kerja Tim Operasional & Jadwal Produksi")
                            st.write("Formulasi keputusan perencanaan berdasarkan asosiasi. Jika Anda memproduksi jenis barang A (atau sekelompok barang), sangat disarankan secara operasional untuk sekaligus menyusun persiapan atau memproduksi barang B untuk menjaga stok gudang atau efisiensi produksi.")
                        
                            if len(rules_df) == 0:
                                st.markdown("""
                                <div style="background-color: #FEF3C7; border-left: 4px solid #D97706; padding: 16px; border-radius: 10px; margin-bottom: 20px;">
                                    <strong style="color: #92400E; font-size: 1.05rem; display: block; margin-bottom: 8px;"> Tidak ditemukan kombinasi produk untuk rekomendasi perencanaan.</strong>
                                    <strong style="color: #B45309; font-size: 0.92rem; display: block; margin-bottom: 4px;">Kemungkinan penyebab:</strong>
                                    <ul style="margin: 0 0 12px 0; padding-left: 20px; font-size: 0.88rem; color: #B45309; line-height: 1.5;">
                                        <li>Nilai minimum support terlalu tinggi.</li>
                                        <li>Nilai minimum confidence terlalu tinggi.</li>
                                        <li>Data transaksi tidak memiliki pola yang memenuhi parameter tersebut.</li>
                                    </ul>
                                    <strong style="color: #B45309; font-size: 0.92rem; display: block; margin-bottom: 4px;">Saran:</strong>
                                    <span style="font-size: 0.88rem; color: #92400E;">Turunkan nilai support atau confidence, kemudian jalankan analisis kembali.</span>
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                sorted_rules = rules_df.sort_values(by=['lift', 'confidence', 'support'], ascending=[False, False, False]).reset_index(drop=True)
                            
                                search_plan = st.text_input("Cari Nama Produk pada Rekomendasi Produksi:", "", key="search_plan_key", help="Ketik nama produk untuk menyaring jadwal rekomendasi produksi.")
                            
                                filtered_plan_rules = []
                                for idx, row in sorted_rules.iterrows():
                                    ant = ", ".join(sorted(list(row['antecedents']))) if isinstance(row['antecedents'], (set, frozenset, list)) else str(row['antecedents'])
                                    con = ", ".join(sorted(list(row['consequents']))) if isinstance(row['consequents'], (set, frozenset, list)) else str(row['consequents'])
                                    if search_plan:
                                        s_term = search_plan.strip().upper()
                                        if s_term not in ant.upper() and s_term not in con.upper():
                                            continue
                                    filtered_plan_rules.append((idx, row, ant, con))
                                
                                if len(filtered_plan_rules) == 0:
                                    st.info(f" Tidak ditemukan rekomendasi produksi yang cocok dengan kata kunci pencarian: **'{search_plan}'**.")
                                else:
                                    total_r = len(sorted_rules)
                                    for idx, row, ant, con in filtered_plan_rules:
                                        conf_pct = row['confidence'] * 100
                                        conf_raw = row['confidence']
                                        lift_val = row['lift']
                                        sup_pct = row['support'] * 100
                                    
                                        if lift_val >= 10 and (conf_raw >= 0.80 or conf_pct >= 80):
                                            priority_badge = " PRIORITAS UTAMA (SANGAT TINGGI)"
                                            badge_bg = "#DC2626"
                                            badge_color = "#FFFFFF"
                                            border_color = "#DC2626"
                                            card_bg = "#FEF2F2"
                                        elif lift_val >= 5 and (conf_raw >= 0.60 or conf_pct >= 60):
                                            priority_badge = " PRIORITAS SEDANG"
                                            badge_bg = "#D97706"
                                            badge_color = "#FFFFFF"
                                            border_color = "#D97706"
                                            card_bg = "#FFFBEB"
                                        else:
                                            priority_badge = " PRIORITAS STANDAR"
                                            badge_bg = "#2563EB"
                                            badge_color = "#FFFFFF"
                                            border_color = "#2563EB"
                                            card_bg = "#EFF6FF"
                                    
                                        # Planning block
                                        st.markdown(f"""
                                        <div style="background-color: {card_bg}; border-left: 5px solid {border_color}; border: 1px solid #E2E8F0; padding: 1.1rem 1.25rem; border-radius: 10px; margin-bottom: 1rem;">
                                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 8px; flex-wrap:wrap; gap:8px;">
                                                <h4 style="color:#1E293B; margin: 0; font-size:1rem; font-weight:700;"> PRODUKSI PRIORITAS #{idx+1}</h4>
                                                <span style="background-color:{badge_bg}; color:{badge_color}; padding: 3px 10px; border-radius: 16px; font-weight:700; font-size:0.72rem; letter-spacing:0.4px;">
                                                    {priority_badge}
                                                </span>
                                            </div>
                                            <p style="margin:2px 0; font-size:1rem; color:#1F2937;">
                                                Apabila merencanakan produksi barang: <strong style="color:#0F766E;">[ {ant} ]</strong>, 
                                                disarankan juga menjadwalkan produksi barang pendukung: <strong style="color:#B45309;">[ {con} ]</strong>.
                                            </p>
                                            <div style="margin-top:10px; display:flex; flex-wrap:wrap; gap:14px; font-size:0.85rem; color:#4B5563; background-color:rgba(255,255,255,0.85); padding:8px 12px; border-radius:8px; border:1px solid rgba(0,0,0,0.04);">
                                                <span> Frekuensi Kemunculan Bersama: <strong>{sup_pct:.2f}%</strong></span>
                                                <span> Kemungkinan Muncul Bersama: <strong>{conf_pct:.2f}%</strong></span>
                                                <span> Kekuatan Hubungan: <strong>{lift_val:.3f}</strong></span>
                                            </div>
                                        </div>
                                        """, unsafe_allow_html=True)
                                
    except Exception as e:
        st.error(f" Terjadi gangguan pemrosesan: {str(e)}")
        st.info("Penyebab umum: File Excel memiliki nama sheet berbeda atau struktur data kolom 'No Invoice' dan 'Item' tidak terbaca secara presisi.")
else:
    # Guidelines on empty state
    st.info("ℹ Silakan unggah file laporan transaksi Anda (.xlsx, .xls, .csv) pada menu Sidebar di sebelah kiri untuk memulai visualisasi analisis pola data mining.")
    
    # Template Laporan Dataset Penjualan
    # Hanya digunakan sebagai contoh format dataset agar pengguna dapat
    # menyesuaikan data dengan atribut yang dibaca aplikasi: No Invoice dan Item.
    template_df = pd.DataFrame({
        "No Invoice": [
            "INV001",
            "INV001",
            "INV002",
            "INV003",
            "INV003"
        ],
        "Item": [
            "PRODUK A",
            "PRODUK B",
            "PRODUK C",
            "PRODUK A",
            "PRODUK D"
        ]
    })

    csv_template = template_df.to_csv(index=False).encode("utf-8-sig")

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        template_df.to_excel(writer, index=False, sheet_name="Data Penjualan")
    excel_template = excel_buffer.getvalue()

    st.markdown("""
    <div style="background-color:#F8FAFC; border:1px solid #CBD5E1;
                border-left:5px solid #2563EB; padding:1.2rem 1.4rem;
                border-radius:12px; margin-bottom:1.2rem;">
        <h3 style="margin:0 0 6px 0; color:#1E3A8A; font-size:1.05rem;">
             Template Laporan Dataset Penjualan
        </h3>
        <p style="margin:0 0 8px 0; color:#475569; font-size:0.88rem; line-height:1.55;">
            Sebelum mengunggah dataset, pengguna dapat menggunakan template berikut
            untuk menyesuaikan struktur laporan dengan atribut yang dibaca aplikasi.
            Template memiliki dua kolom utama, yaitu <strong>No Invoice</strong> dan
            <strong>Item</strong>.
        </p>
        <ul style="margin:6px 0 0 18px; padding:0; color:#475569; font-size:0.86rem; line-height:1.55;">
            <li><strong>No Invoice</strong> digunakan sebagai identitas setiap transaksi.</li>
            <li><strong>Item</strong> digunakan untuk mencatat nama atau kode produk yang dibeli.</li>
            <li>Satu nomor invoice dapat memiliki lebih dari satu baris item.</li>
            <li>Sesuaikan isi template dengan data laporan penjualan yang akan dianalisis.</li>
            <li>Nama kolom <strong>No Invoice</strong> dan <strong>Item</strong> sebaiknya tetap dipertahankan.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    col_template_csv, col_template_excel = st.columns(2)

    with col_template_csv:
        st.download_button(
            label=" Unduh Template CSV",
            data=csv_template,
            file_name="Template_Laporan_Penjualan.csv",
            mime="text/csv",
            use_container_width=True,
            help="Unduh template laporan penjualan dengan kolom No Invoice dan Item."
        )

    with col_template_excel:
        st.download_button(
            label=" Unduh Template Excel",
            data=excel_template,
            file_name="Template_Laporan_Penjualan.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            help="Unduh template laporan penjualan Excel dengan kolom No Invoice dan Item."
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    st.markdown("""
    ###  Panduan Penggunaan (User Guide)
    Selamat datang di **Web Analisis Pola Transaksi Penjualan PT Restu Doro Mandiri**. Ikuti panduan langkah demi langkah berikut untuk mulai menganalisis data transaksi :

    1. Unggah Dataset Penjualan:
       - Buka menu **Unggah Dataset** pada **Sidebar** di sebelah kiri layar.
       - Pilih **Mode Unggah**: *Satu File* untuk menganalisis 1 file laporan, atau *Banyak File* untuk menggabungkan beberapa file transaksi sekaligus.
       - Masukkan file laporan berformat **.xlsx**, **.xls**, atau **.csv** (pastikan file berisi kolom `No Invoice` dan `Item`).

    2. Pengaturan Parameter FP-Growth:
       - Tentukan **Minimum Support** (persentase batas minimum kemunculan produk dalam seluruh transaksi).
       - Tentukan **Minimum Confidence** (tingkat keakuratan / kepastian hubungan antar produk).

    3. Navigasi Fitur Analisis:
       - Analisis FP-Growth: Menampilkan grafik frekuensi produk, aturan asosiasi (*Association Rules*), serta rekomendasi prioritas paket produksi.
       - Dashboard: Menampilkan ringkasan hasil kombinasi, tren transaksi bulanan, serta peringkat produk terlaris.

    """)

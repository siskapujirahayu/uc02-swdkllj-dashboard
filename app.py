from pathlib import Path
from html import escape
import json
import zipfile
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='UC-02 | Revenue Intelligence', page_icon='📊', layout='wide', initial_sidebar_state='expanded')
NAVY='#102D49'; TEAL='#078C89'; BLUE='#3979B7'; AMBER='#D97706'; RED='#BA3B45'; MUTED='#64748B'; GRID='#E5EDF4'; BG='#F2F6FA'
COLORS={'Gradient Boosting':TEAL,'SARIMA':BLUE,'Seasonal Naive':'#97A8BB','Prioritas Pareto':TEAL,'Monitoring':'#A9BED0'}
st.markdown('''<style>
:root {color-scheme: light;}
.stApp {background:linear-gradient(135deg,#E9F3F8 0%,#F6F9FC 48%,#EAF7F5 100%);color:#102D49;}
[data-testid="stHeader"] {background:rgba(242,246,250,.95);}
[data-testid="stSidebar"] {background:linear-gradient(165deg,#DCEAF6 0%,#EDF5FA 48%,#DDF2EF 100%);border-right:1px solid #D9E4EC;}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label {color:#183B54;}
[data-testid="stAppViewContainer"] .main .block-container,.block-container {padding-top:1.65rem;padding-bottom:2rem;max-width:1600px;}
h1,h2,h3 {color:#102D49!important;letter-spacing:-.025em;}
[data-testid="stCaptionContainer"] p {color:#64748B;}
[data-testid="stMarkdownContainer"] p {line-height:1.5;}
[data-testid="stTabs"] [data-baseweb="tab-list"] {gap:1.2rem;background:white;border:1px solid #DFE8F0;border-radius:12px;padding:0 1rem;}
[data-testid="stTabs"] [data-baseweb="tab"] {height:3.4rem;color:#27465E;font-weight:650;}
[data-testid="stTabs"] [aria-selected="true"] {color:#078C89;}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {background:#078C89;}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stContainer"] {border-color:#DFE8F0;}
[data-testid="stPlotlyChart"] {background:white;border-radius:15px;border:1px solid #DFE8F0;padding:8px;}
[data-testid="stDataFrame"] {border-radius:12px;overflow:hidden;border:1px solid #DFE8F0;}
[data-testid="stDownloadButton"] button {border:1px solid #078C89;color:#078C89;background:white;font-weight:600;border-radius:9px;}
.hero {background:radial-gradient(ellipse at 95% 5%,#23B9B0 0%,transparent 44%),linear-gradient(115deg,#0C2442 0%,#195A82 55%,#087D80 100%);border-radius:18px;padding:20px 26px;color:#fff;box-shadow:0 6px 22px #102D4914;margin-bottom:6px;}
.hero .eyebrow {font-size:11px;letter-spacing:2px;font-weight:700;color:#A5E3DF;margin-bottom:9px;}
.hero .headline {font-size:clamp(22px,3vw,36px);line-height:1.13;font-weight:750;letter-spacing:-.8px;color:white;}
.hero .subtitle {font-size:13px;color:#DCEBF1;margin-top:9px;}
.hero .status {display:inline-block;border:1px solid #FFFFFF40;background:#FFFFFF15;border-radius:6px;font-size:11px;padding:5px 9px;margin-top:14px;letter-spacing:.3px;}
.kpi {min-height:112px;background:linear-gradient(135deg,#FFFFFF 10%,var(--tint) 100%);border:1px solid #D7E6F0;border-top:4px solid var(--accent);border-radius:13px;padding:14px 16px;box-shadow:0 3px 12px #102D4908;}
.kpi .label {font-size:12px;font-weight:650;color:#526A80;line-height:1.3;}
.kpi .value {font-size:clamp(18px,1.85vw,29px);font-weight:750;color:#102D49;letter-spacing:-.8px;line-height:1.3;margin:9px 0 3px;overflow-wrap:anywhere;}
.kpi .note {font-size:11px;color:#64748B;line-height:1.4;}
.sidebrand {background:linear-gradient(140deg,#0C2442,#185C80 70%,#078C89);border-radius:12px;color:#E7F3F8;padding:18px 14px;margin:0 0 15px;font-size:12px;}
.sidebrand b {display:block;font-size:18px;color:#FFF;letter-spacing:.2px;margin:4px 0;}
.insight {background:linear-gradient(135deg,#FFFFFF,#EAF7F5);border:1px solid #DFE8F0;border-radius:12px;border-left:4px solid #078C89;padding:14px 18px;color:#27465E;font-size:13px;line-height:1.6;}
.insight b {color:#102D49;}
.disclaimer {font-size:12px;color:#526A80;padding:5px 0 8px;}
[data-testid="stSidebar"] [role="radio"][aria-checked="true"] {accent-color:#078C89;}
[data-testid="stTabs"] [aria-selected="true"] {background:linear-gradient(90deg,#EAF4FB,#E5F7F2);border-radius:8px 8px 0 0;}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(ROOT/'model.joblib')
@st.cache_data
def load_csv(name):
    dates=['periode'] if name in ['history.csv','forecast.csv','test_selected.csv','national_interval.csv','future_features.csv'] else None
    return pd.read_csv(ROOT/name,dtype={'kode_wilayah':str},parse_dates=dates)

bundle=load_model(); config=json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
h=load_csv('history.csv'); f=load_csv('forecast.csv'); t=load_csv('test_selected.csv')
national=load_csv('national_interval.csv'); future=load_csv('future_features.csv'); metrics=load_csv('metrics.csv'); importance=load_csv('importance.csv'); coverage=load_csv('interval_evaluation.csv')
model=config['selected_model']; target=config['target']; potential=config['potential']; keys=['kode_wilayah','periode']
# Inference only. Align forecasts by business key before comparison; never fit here.
if model=='Gradient Boosting':
    pred=np.maximum(0,bundle['gb'].predict(future[config['features']]))
elif model=='SARIMA':
    pred=np.array([max(0,float(np.asarray(bundle['sarima'][row.kode_wilayah].forecast(1))[0])*1e9) if row.kode_wilayah in bundle['sarima'] else row.lag_12 for row in future.itertuples()])
else:
    pred=future.lag_12.to_numpy()
check=future[keys].assign(inference=pred).merge(f[keys+['prediction']],on=keys,validate='one_to_one')
assert len(check)==len(f)==len(future) and np.allclose(check.inference,check.prediction,rtol=1e-7,atol=10), 'Saved model and forecast differ'

LABELS={'lag_12':'Realisasi 12 bulan lalu','lag_1':'Realisasi bulan lalu','lag_2':'Realisasi 2 bulan lalu','lag_3':'Realisasi 3 bulan lalu','lag_6':'Realisasi 6 bulan lalu','rolling_mean_3':'Rata-rata 3 bulan lalu','rolling_mean_6':'Rata-rata 6 bulan lalu','total_potensi_swdkllj':'Total potensi SWDKLLJ','flag_program_intensifikasi':'Program intensifikasi','flag_relaksasi_pkb':'Program relaksasi PKB','jumlah_kendaraan_jatuh_tempo':'Kendaraan jatuh tempo','jumlah_kendaraan_tunggakan':'Kendaraan tunggakan','tarif_rata_rata_swdkllj':'Tarif rata-rata','rasio_realisasi_lag_1':'Rasio realisasi bulan lalu','month_sin':'Siklus bulanan (sin)','month_cos':'Siklus bulanan (cos)','flag_akhir_tahun':'Efek akhir tahun','kode_wilayah':'Kode wilayah','jumlah_hari_kerja':'Hari kerja efektif','jumlah_hari_libur':'Hari libur','time_index':'Indeks waktu','proporsi_potensi_tunggakan':'Proporsi potensi tunggakan'}
def idn(x,n=2):
    return f'{x:,.{n}f}'.translate(str.maketrans(',.','.,')) if pd.notna(x) and np.isfinite(x) else '—'
def rp(x): return 'Rp'+idn(x/1e9)+' M'
def pct(x,n=1): return idn(x,n)+'%' if pd.notna(x) and np.isfinite(x) else '—'
def ratio(a,b): return 100*a/b if b else np.nan
def kpi(col,label,value,note,color):
    tint={TEAL:"#DDF6EF",BLUE:"#DFEDFA",AMBER:"#FFF0D8",RED:"#FCE5E9"}.get(color,"#E8F1F7")
    col.markdown(f'<div class="kpi" style="--accent:{color};--tint:{tint}"><div class="label">{escape(label)}</div><div class="value">{escape(value)}</div><div class="note">{escape(note)}</div></div>',unsafe_allow_html=True)
def insight(text): st.markdown(f'<div class="insight">{text}</div>',unsafe_allow_html=True)
def chart(fig,height=340,**kwargs):
    opts=dict(template='plotly_white',paper_bgcolor='white',plot_bgcolor='white',font=dict(family='Arial, sans-serif',size=12,color=NAVY),margin=dict(l=45,r=28,t=35,b=45),height=height,legend=dict(orientation='h',y=-.22,x=0,font=dict(size=11)),hoverlabel=dict(bgcolor=NAVY,font_color='white'),separators=',.')
    opts.update(kwargs); fig.update_layout(**opts)
    fig.update_xaxes(gridcolor=GRID,zeroline=False,showline=False,automargin=True)
    fig.update_yaxes(gridcolor=GRID,zeroline=False,showline=False,automargin=True)
    st.plotly_chart(fig,use_container_width=True,theme=None,config={'displaylogo':False,'scrollZoom':False})

def show_table(data,formats=None,height=None):
    opts=dict(use_container_width=True,hide_index=True)
    if height: opts['height']=height
    if formats:
        opts['column_config']={c:st.column_config.NumberColumn(format=fmt) for c,fmt in formats.items() if c in data.columns}
    st.dataframe(data,**opts)

# Recover historical business targets from the same run's archived input.
# The earlier dashboard history export intentionally contains only actual and potential.
@st.cache_data
def enrich_history(history, archive_path, archive_mtime, target_col, potential_col):
    if 'target_penerimaan' in history.columns or not archive_path:
        return history, ''
    try:
        with zipfile.ZipFile(archive_path) as z:
            member=next(n for n in z.namelist() if n.rsplit('/',1)[-1]=='01_dummy_historis_uc02.csv')
            raw=pd.read_csv(z.open(member),dtype={'kode_wilayah':str},parse_dates=['periode']).drop_duplicates()
        needed=['kode_wilayah','periode',target_col,potential_col,'target_penerimaan']
        ref=raw[needed].rename(columns={target_col:'_actual_check',potential_col:'_potential_check'})
        merged=history.merge(ref,on=['kode_wilayah','periode'],how='left',validate='one_to_one')
        if len(merged)!=len(history) or not np.allclose(merged[target_col],merged._actual_check) or not np.allclose(merged[potential_col],merged._potential_check):
            raise ValueError('Arsip tidak cocok dengan histori model')
        return merged.drop(columns=['_actual_check','_potential_check']), ''
    except (OSError, ValueError, KeyError, StopIteration, zipfile.BadZipFile) as exc:
        return history, 'Target historis tidak tersedia atau tidak cocok dengan arsip data.'
archive=next((p for p in [ROOT.parent/'data_dummy.zip', ROOT/'data_dummy.zip'] if p.is_file()),None)
h, target_note=enrich_history(h,str(archive) if archive else '',archive.stat().st_mtime if archive else 0,target,potential)
MONTHS=['Januari','Februari','Maret','April','Mei','Juni','Juli','Agustus','September','Oktober','November','Desember']
def month_label(x):
    x=pd.Timestamp(x); return f'{MONTHS[x.month-1]} {x.year}'
forecast_date=pd.Timestamp(f.periode.max())
months=sorted(pd.Timestamp(x) for x in h.periode.unique())
period_options=months+[forecast_date]
st.sidebar.markdown('<div class="sidebrand">UC-02 / SISTEM KECERDASAN BUATAN<b>Revenue Intelligence</b>SWDKLLJ · Simulasi akademik</div>',unsafe_allow_html=True)
st.sidebar.markdown('**Filter analisis**')
region=st.sidebar.selectbox('Cakupan wilayah',['Nasional (29 Kantor Wilayah)']+sorted(f.nama_wilayah.unique().tolist()))
mode=st.sidebar.radio('Jenis periode',['Bulanan','Rentang historis'],horizontal=True)
if mode=='Bulanan':
    selected=st.sidebar.selectbox('Periode analisis',period_options,index=len(period_options)-1,format_func=lambda x:month_label(x)+(' — Prediksi' if x==forecast_date else ''))
    start_period=end_period=selected
else:
    start_period,end_period=st.sidebar.select_slider('Rentang periode historis',options=months,value=(months[-12],months[-1]),format_func=month_label)
    selected=end_period
is_future=mode=='Bulanan' and selected==forecast_date
period_label=month_label(selected) if start_period==end_period else f'{month_label(start_period)} – {month_label(end_period)}'
level=st.sidebar.radio('Interval prediksi nominal',[80,95],index=0,format_func=lambda x:f'{x}%')
window=st.sidebar.selectbox('Rentang grafik tren',['12 bulan','24 bulan','36 bulan','Seluruh histori'],index=1)
st.sidebar.divider(); st.sidebar.markdown('**Konfigurasi model**'); st.sidebar.caption(f'Model: {model} · Horizon: 1 bulan · Seed: {config.get("seed",42)}')
st.sidebar.success('Model tersimpan berhasil diverifikasi.'); st.sidebar.caption('Dashboard hanya melakukan inference, tanpa training ulang.')
all_region=region.startswith('Nasional (')
ff=f.copy() if all_region else f[f.nama_wilayah==region].copy()
ht=h if all_region else h[h.nama_wilayah==region]
tt=t if all_region else t[t.nama_wilayah==region]
if is_future:
    ranked=f.sort_values('ranking_prioritas').copy()
else:
    hist=h[h.periode.between(start_period,end_period)]
    cols_to_sum=[target,potential]+(['target_penerimaan'] if 'target_penerimaan' in hist else [])
    ranked=hist.groupby(['kode_wilayah','nama_wilayah'],as_index=False)[cols_to_sum].sum(min_count=1).rename(columns={target:'prediction'})
    ranked['gap_potensi']=ranked[potential]-ranked.prediction
    ranked=ranked.sort_values(['gap_potensi','kode_wilayah'],ascending=[False,True]).reset_index(drop=True)
    ranked['ranking_prioritas']=np.arange(1,len(ranked)+1)
    positive=ranked.gap_potensi.clip(lower=0); total_positive=positive.sum()
    ranked['kategori_prioritas']=np.where((positive>0)&((positive.cumsum()-positive)<.8*total_positive),'Prioritas Pareto','Monitoring')
    ranked['rasio_prediksi_pct']=100*ranked.prediction/ranked[potential].replace(0,np.nan)
    if 'target_penerimaan' in ranked:
        ranked['gap_target']=ranked.target_penerimaan-ranked.prediction
        ranked['pencapaian_target_pct']=100*ranked.prediction/ranked.target_penerimaan.replace(0,np.nan)
        ranked['early_warning']=np.where(ranked.prediction>=ranked.target_penerimaan,'Tercapai','Belum tercapai')
    ranked['alasan']='Berdasarkan selisih potensi dan realisasi historis; bukan penjelasan model.'
    ranked['rekomendasi']=np.where(ranked.kategori_prioritas=='Prioritas Pareto','Telaah gap historis dan verifikasi potensi','Monitoring tren historis')
focus=ranked.copy() if all_region else ranked[ranked.nama_wilayah==region].copy()
fc=focus.prediction.sum(); pot=focus[potential].sum(); gap=focus.gap_potensi.sum(); has_target='target_penerimaan' in focus and focus.target_penerimaan.notna().all(); tgt=focus.target_penerimaan.sum() if has_target else np.nan
kind='Prediksi' if is_future else 'Realisasi'
status='FORECAST • 1 BULAN' if is_future else 'HISTORIS • DATA SIMULASI'
st.markdown(f'<div class="hero"><div class="eyebrow">UC-02 &nbsp; / &nbsp; REVENUE ANALYTICS &nbsp; / &nbsp; {status}</div><div class="headline">Revenue Intelligence Dashboard</div><div class="subtitle">Monitoring realisasi &amp; potensi penerimaan SWDKLLJ &nbsp; · &nbsp; {escape(period_label)}</div><div class="status">{escape(region)} &nbsp; | &nbsp; {escape(model)} &nbsp; | &nbsp; {"Prediksi nominal "+str(level)+"%" if is_future else "Realisasi historis"}</div></div>',unsafe_allow_html=True)
st.markdown('<div class="disclaimer">DATA DUMMY • Simulasi akademik, bukan data atau kinerja aktual Jasa Raharja. Interval empiris bukan jaminan.</div>',unsafe_allow_html=True)
cols=st.columns(4)
kpi(cols[0],kind+' penerimaan',rp(fc),'Estimasi satu bulan ke depan' if is_future else 'Realisasi historis sintetis',TEAL)
kpi(cols[1],'Potensi penerimaan',rp(pot),'Cakupan potensi periode terpilih',BLUE)
kpi(cols[2],'Gap terhadap potensi',rp(gap),f'{pct(ratio(gap,pot))} dari potensi',AMBER)
if has_target:
    achievement=ratio(fc,tgt); kpi(cols[3],'Pencapaian target',pct(achievement),f'Target {rp(tgt)}',TEAL if achievement>=100 else RED)
else: kpi(cols[3],'Rasio '+kind.lower(),pct(ratio(fc,pot)),'Terhadap potensi · target tidak tersedia',TEAL)
st.caption('M = miliar rupiah. KPI mengikuti filter cakupan dan periode.'+(' Potensi beberapa bulan merupakan penjumlahan snapshot bulanan, bukan kewajiban unik.' if mode=='Rentang historis' else ''))
if not is_future and not has_target: st.caption(target_note or 'Target historis tidak tersedia dalam ekspor; rasio terhadap potensi ditampilkan sebagai pengganti.')
if all_region:
    band=national.sort_values('periode'); foot='Interval agregat dikalibrasi menggunakan residual agregat bulanan (11 bulan); estimasi 95% empiris sangat terbatas.'
else:
    band=pd.concat([tt[['periode','prediction',f'lower_{level}',f'upper_{level}']],ff[['periode','prediction',f'lower_{level}',f'upper_{level}']]]).sort_values('periode'); foot='Interval wilayah memakai kalibrasi residual relatif lintas wilayah; coverage tidak dijamin per wilayah.'
last=band.iloc[-1]
actual_cols=[target,potential]+(['target_penerimaan'] if 'target_penerimaan' in ht else [])
actual=ht.groupby('periode',as_index=False)[actual_cols].sum(min_count=1)
trend_start=months[0] if window=='Seluruh histori' else end_period-pd.DateOffset(months=int(window.split()[0])-1)
trend_start=min(start_period,trend_start)
actual=actual[actual.periode.between(trend_start,end_period)]
plot_band=band[band.periode.between(trend_start,end_period)]
pareto_count=int((ranked.kategori_prioritas=='Prioritas Pareto').sum())
summary, priority, evaluation, explain = st.tabs(['01  Ringkasan eksekutif','02  Prioritas wilayah','03  Evaluasi model','04  Explainable AI'])
with summary:
    st.subheader('Tren penerimaan, potensi dan proyeksi')
    left,right=st.columns([2.4,1])
    with left:
        fig=go.Figure()
        if len(plot_band):
            fig.add_scatter(x=plot_band.periode,y=plot_band[f'lower_{level}']/1e9,line=dict(width=0),showlegend=False,hoverinfo='skip')
            fig.add_scatter(x=plot_band.periode,y=plot_band[f'upper_{level}']/1e9,fill='tonexty',fillcolor='rgba(24,159,164,.19)',line=dict(width=0),name=f'Interval {level}%',hoverinfo='skip')
        plan=actual[['periode',potential]+(['target_penerimaan'] if 'target_penerimaan' in actual else [])].copy()
        if is_future:
            plan=pd.concat([plan,pd.DataFrame([{'periode':forecast_date,potential:pot,**({'target_penerimaan':tgt} if has_target else {})}])],ignore_index=True)
        fig.add_scatter(x=plan.periode,y=plan[potential]/1e9,name='Potensi',line=dict(color=BLUE,width=2),hovertemplate='%{y:,.2f} M<extra>Potensi</extra>')
        if 'target_penerimaan' in plan: fig.add_scatter(x=plan.periode,y=plan.target_penerimaan/1e9,name='Target',line=dict(color=AMBER,width=1.8,dash='dot'),hovertemplate='%{y:,.2f} M<extra>Target</extra>')
        fig.add_scatter(x=actual.periode,y=actual[target]/1e9,name='Realisasi historis',line=dict(color=NAVY,width=2.8),mode='lines+markers',marker=dict(size=4),hovertemplate='%{y:,.2f} M<extra>Realisasi</extra>')
        if len(plot_band): fig.add_scatter(x=plot_band.periode,y=plot_band.prediction/1e9,name='Prediksi / backtest',line=dict(color=TEAL,dash='dash',width=2.8),mode='lines+markers',marker=dict(size=5),hovertemplate='%{y:,.2f} M<extra>Prediksi</extra>')
        if start_period!=end_period: fig.add_vrect(x0=start_period-pd.Timedelta(days=12),x1=end_period+pd.Timedelta(days=12),fillcolor='rgba(57,121,183,.06)',line_width=0,layer='below')
        else: fig.add_vline(x=selected.to_pydatetime().timestamp()*1000,line_dash='dot',line_color=BLUE,opacity=.65)
        fig.update_yaxes(title='Rp miliar'); fig.update_xaxes(tickformat='%b %Y',nticks=8)
        chart(fig,390,hovermode='x unified'); st.caption(foot if len(plot_band) else 'Periode ini berada di luar backtest yang disimpan; hanya realisasi historis dan data perencanaan ditampilkan.')
    with right:
        if is_future:
            st.markdown('**Rentang prediksi Desember**')
            insight(f'<b>Batas bawah</b><br><span style="font-size:23px;color:{BLUE};font-weight:700">{rp(last[f"lower_{level}"])}</span><br><br><b>Prediksi utama</b><br><span style="font-size:27px;color:{TEAL};font-weight:750">{rp(fc)}</span><br><br><b>Batas atas</b><br><span style="font-size:23px;color:{BLUE};font-weight:700">{rp(last[f"upper_{level}"])}</span>')
            st.caption(f'Interval nominal {level}% • {month_label(forecast_date)}')
        else:
            st.markdown('**Ringkasan periode historis**')
            insight(f'<b>Rasio realisasi terhadap potensi</b><br><span style="font-size:28px;color:{TEAL};font-weight:750">{pct(ratio(fc,pot))}</span><br><br><b>Jumlah bulan:</b> {len(pd.date_range(start_period,end_period,freq="MS"))}<br><b>Gap terhadap potensi:</b> {rp(gap)}')
            if start_period==end_period and selected in set(band.periode):
                row=band[band.periode==selected].iloc[0]; insight(f'<b>Backtest bulan terpilih</b><br>Prediksi: {rp(row.prediction)}<br>Interval {level}%: {rp(row[f"lower_{level}"])} – {rp(row[f"upper_{level}"])}')
        if has_target: insight(f'<b>Target penerimaan:</b> {rp(tgt)}<br><b>Selisih target − {kind.lower()}:</b> {rp(tgt-fc)}')
    st.subheader('Peluang penerimaan')
    a,b=st.columns([1,1.5])
    with a:
        if 0<=fc<=pot and pot>0:
            fig=go.Figure(go.Pie(labels=[kind,'Potensi belum terealisasi'],values=[fc,pot-fc],hole=.74,marker=dict(colors=[TEAL,'#DCE8F4'],line=dict(color='white',width=2)),textinfo='none',sort=False,hovertemplate='%{label}: %{percent}<extra></extra>'))
            fig.add_annotation(text=f'<b>{pct(ratio(fc,pot))}</b><br><span style="font-size:12px">Rasio {kind.lower()}</span>',x=.5,y=.5,showarrow=False,font=dict(size=23,color=NAVY)); chart(fig,285,margin=dict(l=10,r=10,t=10,b=55))
        else: insight('Nilai berada di luar cakupan potensi atau potensi tidak tersedia. Rasio perlu diverifikasi.')
    with b:
        top=focus.nlargest(8,'gap_potensi').sort_values('gap_potensi'); fig=go.Figure(go.Bar(x=top.gap_potensi/1e9,y=top.nama_wilayah,orientation='h',marker=dict(color=top.gap_potensi/1e9,colorscale=[[0,'#8CD6D0'],[.5,'#2D9CA9'],[1,'#174B78']],showscale=False),text=[idn(v/1e9,1) for v in top.gap_potensi],textposition='outside',cliponaxis=False,hovertemplate='%{y}: Rp%{x:,.2f} M<extra></extra>'))
        fig.update_xaxes(title='Gap potensi (Rp miliar)',range=[min(0,float(top.gap_potensi.min()/1e9)*1.15),max(1,float(top.gap_potensi.max()/1e9)*1.25)]); chart(fig,315,showlegend=False,margin=dict(l=10,r=48,t=8,b=40))
    if all_region: insight(f'<b>Fokus Pareto:</b> {pareto_count} dari {len(ranked)} wilayah masuk prioritas berdasarkan sekitar 80% gap positif pada periode terpilih.')
    else: insight(f'<b>{escape(region)}:</b> {escape(str(focus.iloc[0].kategori_prioritas))} · {escape(str(focus.iloc[0].rekomendasi))}')

with priority:
    st.subheader('Prioritas wilayah berdasarkan gap potensi')
    st.caption(f'{period_label} · Ranking dihitung untuk seluruh wilayah pada periode terpilih; filter wilayah tidak mengubah ranking nasional. '+('Risiko berdasarkan interval 80% tersimpan.' if is_future else 'Status target berdasarkan realisasi, bukan risiko prediktif.'))
    if all_region:
        p=ranked[ranked.gap_potensi>0].copy(); p['cum']=100*p.gap_potensi.cumsum()/p.gap_potensi.sum() if len(p) else 0
        if len(p):
            fig=make_subplots(specs=[[{'secondary_y':True}]])
            fig.add_trace(go.Bar(x=p.nama_wilayah,y=p.gap_potensi/1e9,name='Gap positif',marker_color=[TEAL if c=='Prioritas Pareto' else '#B8CEE3' for c in p.kategori_prioritas]),secondary_y=False)
            fig.add_trace(go.Scatter(x=p.nama_wilayah,y=p['cum'],name='Kumulatif (%)',line=dict(color=AMBER,width=2.5),mode='lines+markers',marker=dict(size=5)),secondary_y=True)
            fig.add_hline(y=80,line_dash='dash',line_color=RED,secondary_y=True)
            fig.update_yaxes(title_text='Gap (Rp miliar)',secondary_y=False);fig.update_yaxes(title_text='Kumulatif (%)',range=[0,110],secondary_y=True);fig.update_xaxes(tickangle=-45);chart(fig,430,margin=dict(l=40,r=40,t=20,b=105))
    raw_cols=['ranking_prioritas','nama_wilayah','prediction',potential,'gap_potensi','rasio_prediksi_pct','kategori_prioritas','alasan','rekomendasi']
    if has_target: raw_cols[5:5]=['target_penerimaan','gap_target','pencapaian_target_pct','early_warning']
    view=focus[raw_cols].copy(); label_map={'ranking_prioritas':'Rank','nama_wilayah':'Wilayah','prediction':kind+' (M)',potential:'Potensi (M)','gap_potensi':'Gap potensi (M)','target_penerimaan':'Target (M)','gap_target':'Gap target (M)','pencapaian_target_pct':'Capaian (%)','early_warning':'Risiko' if is_future else 'Status target','rasio_prediksi_pct':'Rasio (%)','kategori_prioritas':'Prioritas','alasan':'Pendorong prediksi','rekomendasi':'Rekomendasi'}
    for c in ['prediction',potential,'gap_potensi','target_penerimaan','gap_target']:
        if c in view: view[c]=view[c]/1e9
    view=view.rename(columns=label_map)
    core=[c for c in view.columns if c not in ['Pendorong prediksi','Rekomendasi']]
    def risk_style(val):
        s=str(val).lower()
        return 'color:#BA3B45;font-weight:700;background-color:#FCE8EA' if 'tinggi' in s or 'belum tercapai' in s else 'color:#B2690B;font-weight:600;background-color:#FFF3DE' if 'rentan' in s or 'di bawah' in s else 'color:#087D80;font-weight:600' if 'tercapai' in s or 'aman' in s or 'pareto' in s else ''
    sty=view[core].style.format({c:lambda x:idn(x,2) for c in core if c.endswith('(M)') or c.endswith('(%)')})
    for c in ['Risiko','Status target','Prioritas']:
        if c in core: sty=sty.map(risk_style,subset=[c])
    st.dataframe(sty,use_container_width=True,hide_index=True,height=min(590,80+35*len(view)))
    st.markdown('**Detail rekomendasi dan alasan**')
    chosen=st.selectbox('Pilih wilayah untuk melihat detail',focus.nama_wilayah.tolist(),key='detail_wilayah')
    detail=focus[focus.nama_wilayah==chosen].iloc[0]
    insight(f'<b>{escape(chosen)} · Rank {int(detail.ranking_prioritas)}</b><br>{escape(str(detail.alasan))}<br><b>Rekomendasi:</b> {escape(str(detail.rekomendasi))}')
    export=focus[raw_cols].copy().rename(columns={'prediction':'prediksi_rp' if is_future else 'realisasi_rp','rasio_prediksi_pct':'rasio_pct'})
    export.insert(0,'periode_awal',start_period.date()); export.insert(1,'periode_akhir',end_period.date())
    st.download_button('Unduh tabel prioritas (CSV)',export.to_csv(index=False).encode('utf-8-sig'),'prioritas_uc02.csv','text/csv')

with evaluation:
    st.subheader('Keandalan model forecasting')
    st.caption('Metrik pada bagian ini berlaku untuk seluruh wilayah (348 observasi wilayah-bulan per periode), tidak mengikuti filter wilayah maupun periode.')
    phases=metrics.phase.unique().tolist(); test_phase=next((x for x in phases if 'test' in x.lower()),phases[-1]); test=metrics[metrics.phase==test_phase]; best=test[test.model==model].iloc[0]
    c=st.columns(4); kpi(c[0],'sMAPE final testing',pct(best.sMAPE_pct,2),'Kesalahan relatif simetris',TEAL); kpi(c[1],'MAE',rp(best.MAE_Juta*1e6),'Rata-rata error absolut',BLUE); kpi(c[2],'RMSE',rp(best.RMSE_Juta*1e6),'Penalti lebih besar pada error ekstrem',BLUE); kpi(c[3],'Improvement vs baseline',pct(best.improvement_vs_baseline_pct,2),'Pengurangan sMAPE relatif',TEAL if best.improvement_vs_baseline_pct>=0 else RED)
    a,b=st.columns(2)
    with a:
        st.markdown('**Perbandingan sMAPE — final testing**'); ordered=test.sort_values('sMAPE_pct',ascending=False); fig=go.Figure(go.Bar(x=ordered.sMAPE_pct,y=ordered.model,orientation='h',marker_color=[COLORS.get(x,BLUE) for x in ordered.model],text=[pct(x,2) for x in ordered.sMAPE_pct],textposition='outside',cliponaxis=False));fig.update_xaxes(title='sMAPE (%)',range=[0,max(1,ordered.sMAPE_pct.max()*1.25)]);chart(fig,295,showlegend=False,margin=dict(l=10,r=45,t=15,b=40))
    with b:
        st.markdown('**Stabilitas validation vs testing**'); fig=go.Figure()
        for phase in phases:
            d=metrics[metrics.phase==phase];fig.add_bar(x=d.model,y=d.sMAPE_pct,name=phase,marker_color=TEAL if phase==test_phase else '#A9BED0',text=[idn(v,2) for v in d.sMAPE_pct],textposition='auto')
        fig.update_yaxes(title='sMAPE (%)');chart(fig,295,barmode='group')
    m=metrics[['phase','model','n','fallback_count','MAE_Juta','RMSE_Juta','MAPE_pct','sMAPE_pct','improvement_vs_baseline_pct']].rename(columns={'phase':'Periode','model':'Model','n':'Observasi','fallback_count':'Fallback','MAE_Juta':'MAE (juta)','RMSE_Juta':'RMSE (juta)','MAPE_pct':'MAPE (%)','sMAPE_pct':'sMAPE (%)','improvement_vs_baseline_pct':'Improvement (%)'})
    show_table(m,{x:'%.2f' for x in m.columns[4:]});st.caption('Model dipilih menggunakan validation 2024. Final testing Des 2025–Nov 2026 menggunakan rolling one-step-ahead. SARIMA fallback dicatat jika terjadi.')
    st.subheader('Evaluasi interval prediksi')
    cv=coverage.copy(); fig=go.Figure()
    for scope,d in cv.groupby('scope',sort=False): fig.add_bar(x=[f'{int(v)}%' for v in d.nominal_pct],y=d.coverage_pct,name=scope,marker_color=TEAL if scope=='Wilayah-bulan' else BLUE,text=[pct(v,1) for v in d.coverage_pct],textposition='auto')
    fig.add_scatter(x=['80%','95%'],y=[80,95],name='Coverage nominal',mode='lines+markers',line=dict(color=AMBER,dash='dash',width=2)); fig.update_yaxes(range=[0,105],title='Coverage aktual (%)');chart(fig,310,barmode='group'); show_table(cv.rename(columns={'scope':'Cakupan','nominal_pct':'Nominal (%)','coverage_pct':'Aktual (%)','n':'Observasi','mean_width_juta':'Lebar rata-rata (juta)'}),{'Aktual (%)':'%.2f','Lebar rata-rata (juta)':'%.2f'}); st.caption('Coverage empiris dapat berada di bawah target nominal; sampel agregat bulanan terbatas.')

with explain:
    st.subheader('Apa yang mendorong hasil prediksi?')
    st.caption('Feature importance global berasal dari Gradient Boosting, bukan ukuran sebab-akibat. Tidak berubah mengikuti filter wilayah maupun periode.')
    imp=importance.head(12).sort_values('importance').copy();imp['label']=imp.feature.map(lambda s:LABELS.get(s,s));fig=go.Figure(go.Bar(x=imp.importance*100,y=imp.label,orientation='h',marker=dict(color=[TEAL if i>=len(imp)-3 else '#A9BED0' for i in range(len(imp))]),text=[pct(x*100,2) for x in imp.importance],textposition='outside',cliponaxis=False));fig.update_xaxes(title='Feature importance (%)',range=[0,max(1,imp.importance.max()*125)]);chart(fig,475,showlegend=False,margin=dict(l=10,r=65,t=10,b=40))
    if len(imp):
        strongest=imp.iloc[-1]; insight(f'<b>Fitur dominan:</b> {escape(str(strongest.label))} ({pct(strongest.importance*100,2)}). Nilai ini menggambarkan kontribusi relatif pada pemisahan pohon, bukan bukti dampak kausal.')
    st.markdown(f'**Penjelasan prediksi per wilayah — {month_label(forecast_date)}**'); st.caption('Penjelasan lokal hanya tersedia untuk forecast akhir; tidak mengikuti filter periode historis.'); chosen=st.selectbox('Kantor Wilayah',ff.nama_wilayah.tolist(),key='explain_region'); row=ff[ff.nama_wilayah==chosen].iloc[0]; insight(f'<b>{escape(chosen)}</b> · Prediksi {rp(row.prediction)}<br>{escape(str(row.alasan))}'); st.caption('Alasan berasal dari kontribusi jalur pohon bila Gradient Boosting dipilih, atau lag historis bila model lain dipilih. M pada alasan = miliar rupiah.')
    st.markdown('**Arah tindak lanjut**'); insight('Verifikasi potensi, telaah komposisi tunggakan, evaluasi kanal pembayaran, dan monitoring tren. Tidak ada rekomendasi otomatis untuk tindakan terhadap individu.')

st.divider(); st.caption('UC-02 • Sistem Kecerdasan Buatan • Simulasi akademik • Model inference terverifikasi, tanpa training ulang.')

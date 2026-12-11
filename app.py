from pathlib import Path
import json, joblib, numpy as np, pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='UC-02 | SWDKLLJ', layout='wide')
@st.cache_resource
def load_model():
    return joblib.load(ROOT/'model.joblib')
@st.cache_data
def load_csv(name):
    return pd.read_csv(ROOT/name, dtype={'kode_wilayah':str}, parse_dates=['periode'] if name in ['history.csv','forecast.csv','test_selected.csv','national_interval.csv','future_features.csv'] else None)

bundle=load_model(); config=json.loads((ROOT/'config.json').read_text())
h=load_csv('history.csv'); f=load_csv('forecast.csv'); t=load_csv('test_selected.csv'); national=load_csv('national_interval.csv'); future=load_csv('future_features.csv'); metrics=load_csv('metrics.csv'); importance=load_csv('importance.csv')
model=config['selected_model']; target=config['target']; potential=config['potential']
st.title('UC-02 | Revenue Intelligence')
st.caption('DATA DUMMY • Peramalan penerimaan SWDKLLJ • 29 wilayah • Desember 2026')
st.warning('Simulasi akademik, bukan data atau kinerja aktual Jasa Raharja. Rentang prediksi empiris, bukan jaminan.')
# Inference from saved model: no fit in dashboard.
if model=='Gradient Boosting':
    pred=np.maximum(0,bundle['gb'].predict(future[config['features']]))
elif model=='SARIMA':
    pred=np.array([max(0,float(np.asarray(bundle['sarima'][k].forecast(1))[0])*1e9) if k in bundle['sarima'] else row.lag_12 for k,row in zip(future.kode_wilayah,future.itertuples())])
else: pred=future.lag_12.to_numpy()
assert np.allclose(pred,f.prediction.to_numpy(),rtol=1e-7,atol=10), 'Saved model and forecast differ'
region=st.sidebar.selectbox('Wilayah',['Seluruh wilayah']+sorted(f.nama_wilayah.unique().tolist()))
level=st.sidebar.radio('Interval nominal', [80,95],index=0)
st.sidebar.caption('Model: '+model+' | horizon satu bulan')
ff=f if region=='Seluruh wilayah' else f[f.nama_wilayah==region]
ht=h if region=='Seluruh wilayah' else h[h.nama_wilayah==region]
tt=t if region=='Seluruh wilayah' else t[t.nama_wilayah==region]
fmt=lambda x: f'Rp{x/1e9:,.2f} M'
k1,k2,k3,k4=st.columns(4)
k1.metric('Prediksi Des 2026',fmt(ff.prediction.sum())); k2.metric('Potensi',fmt(ff[potential].sum())); k3.metric('Gap potensi',fmt(ff.gap_potensi.sum()))
if 'target_penerimaan' in ff: k4.metric('Pencapaian target',f'{100*ff.prediction.sum()/ff.target_penerimaan.sum():.1f}%')
else: k4.metric('Rasio realisasi prediksi',f'{100*ff.prediction.sum()/ff[potential].sum():.1f}%')
if region=='Seluruh wilayah':
    band=national.sort_values('periode'); foot='Interval agregat dikalibrasi dari residual agregat bulanan (11 bulan); estimasi 95% empiris sangat terbatas.'
else:
    band=pd.concat([tt[['periode','prediction',f'lower_{level}',f'upper_{level}']],ff[['periode','prediction',f'lower_{level}',f'upper_{level}']]]).sort_values('periode'); foot='Interval wilayah memakai kalibrasi residual relatif lintas wilayah; coverage tidak dijamin per wilayah.'
actual=ht.groupby('periode',as_index=False)[target].sum().tail(24)
fig=go.Figure(); fig.add_scatter(x=band.periode,y=band[f'lower_{level}']/1e9,line=dict(width=0),showlegend=False,hoverinfo='skip'); fig.add_scatter(x=band.periode,y=band[f'upper_{level}']/1e9,fill='tonexty',fillcolor='rgba(55,135,170,.18)',line=dict(width=0),name=f'Interval {level}%'); fig.add_scatter(x=actual.periode,y=actual[target]/1e9,name='Aktual historis',line=dict(color='#143B54')); fig.add_scatter(x=band.periode,y=band.prediction/1e9,name='Prediksi',line=dict(color='#07868B',dash='dash'),mode='lines+markers'); fig.update_layout(yaxis_title='Rp miliar',hovermode='x unified',legend_orientation='h',height=420); st.plotly_chart(fig,use_container_width=True); st.caption(foot)
st.subheader('Prioritas wilayah | gap terhadap potensi')
cols=['ranking_prioritas','nama_wilayah','prediction',potential,'gap_potensi','rasio_prediksi_pct','kategori_prioritas','alasan','rekomendasi']
if 'target_penerimaan' in f: cols[5:5]=['target_penerimaan','gap_target','pencapaian_target_pct','early_warning']
view=ff[cols].sort_values('ranking_prioritas'); st.dataframe(view,use_container_width=True,hide_index=True); st.download_button('Unduh tabel prioritas',view.to_csv(index=False),'prioritas.csv','text/csv')
fig=px.bar(ff.sort_values('gap_potensi',ascending=False),x='nama_wilayah',y='gap_potensi',color='kategori_prioritas',labels={'gap_potensi':'Gap potensi (Rp)','nama_wilayah':'Wilayah'}); st.plotly_chart(fig,use_container_width=True)
st.subheader('Keandalan model'); st.dataframe(metrics,use_container_width=True,hide_index=True); st.caption('Pemilihan model memakai validation 2024. Final testing Des 2025–Nov 2026 tidak digunakan untuk tuning; rolling one-step-ahead. SARIMA fallback, bila terjadi, dicatat dalam tabel.')
coverage=load_csv('interval_evaluation.csv'); st.dataframe(coverage,use_container_width=True,hide_index=True)
st.subheader('Pendorong model Gradient Boosting'); st.plotly_chart(px.bar(importance.head(12).sort_values('importance'),x='importance',y='feature',orientation='h'),use_container_width=True); st.caption('Impurity importance dari model akhir; bukan ukuran sebab-akibat. Alasan wilayah pada tabel berasal dari kontribusi jalur pohon jika GB dipilih, atau lag historis bila model lain dipilih.')
st.info('Tindak lanjut: verifikasi data, telaah komposisi tunggakan, dan evaluasi kanal pembayaran. Tidak ada rekomendasi otomatis untuk tindakan terhadap individu.')

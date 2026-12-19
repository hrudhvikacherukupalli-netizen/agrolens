"""Local single-user workspace; no model changes."""
import sqlite3,json
from pathlib import Path
from datetime import date
import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import ImageStat
import requests
DB=Path(__file__).resolve().parent/'agrolens_workspace.sqlite3'
KEYS=('assessments','care_tasks','care_source','planner_tasks','workspace_theme','farm_profiles','farm_notes')
def connect():
    c=sqlite3.connect(DB,timeout=10)
    c.execute('CREATE TABLE IF NOT EXISTS workspace (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    return c
def restore():
    if st.session_state.get('_workspace_loaded'):return
    try:
        with connect() as c:
            for k,v in c.execute('SELECT key,value FROM workspace'):
                if k in KEYS:st.session_state[k]=json.loads(v)
        st.session_state['_workspace_loaded']=True
    except Exception as e:st.error('Local records could not be loaded: '+str(e))
def save():
    if not st.session_state.get('_workspace_loaded'):return
    try:
        with connect() as c:
            c.executemany('INSERT OR REPLACE INTO workspace VALUES (?,?)',[(k,json.dumps(st.session_state[k],ensure_ascii=False)) for k in KEYS if k in st.session_state])
    except Exception as e:st.error('Local records could not be saved: '+str(e))
def photo_check(im):
    if min(im.size)<224:st.warning('Small photo: fine symptoms may be difficult to distinguish.')
    mean=ImageStat.Stat(im.convert('L').resize((128,128))).mean[0]
    if mean<40 or mean>225:st.warning('Photo may be too dark or bright. Try even daylight.')
def prediction_chart(result,readable):
    rows=[(result['label'],result['confidence'])]+list(result['alternatives'])
    df=pd.DataFrame([(readable(k),v) for k,v in rows],columns=['Condition','Model score'])
    fig=px.bar(df,x='Model score',y='Condition',orientation='h',range_x=[0,100],color_discrete_sequence=['#73ae83'])
    fig.update_layout(height=220,margin=dict(l=0,r=10,t=10,b=0),yaxis=dict(autorange='reversed'),xaxis_title='Model score (%)')
    st.plotly_chart(fig,use_container_width=True)
def render(page,crops,library,readable):
    import agrolens_ui as ui
    if page=='My Farm':
        ui.page_header('My Farm','Keep crop profiles and field observations on this computer.','FIELD JOURNAL')
        profiles=st.session_state.setdefault('farm_profiles',[])
        notes=st.session_state.setdefault('farm_notes',[])
        with st.form('new_profile',clear_on_submit=True):
            a,b=st.columns(2)
            name=a.text_input('Plot name'); crop=b.selectbox('Crop',crops)
            variety=a.text_input('Variety'); planted=b.date_input('Planting date',date.today())
            stage=st.selectbox('Growth stage',['Seedling','Vegetative','Flowering','Fruiting','Harvest','Other'])
            if st.form_submit_button('Save crop profile',type='primary'):
                if name.strip():profiles.append(dict(plot=name.strip(),crop=crop,variety=variety,planted=str(planted),stage=stage));save();st.success('Profile saved.')
                else:st.warning('Enter a plot name.')
        if profiles:st.dataframe(pd.DataFrame(profiles),use_container_width=True,hide_index=True)
        with st.form('field_note',clear_on_submit=True):
            plot=st.selectbox('Plot',['General']+[p['plot'] for p in profiles]); note=st.text_area('Observation')
            if st.form_submit_button('Save observation'):
                if note.strip():notes.append(dict(date=str(date.today()),plot=plot,note=note.strip()));save();st.success('Observation saved.')
        if notes:st.dataframe(pd.DataFrame(notes),use_container_width=True,hide_index=True)
        st.download_button('Export local records (JSON)',json.dumps({k:st.session_state.get(k) for k in KEYS},ensure_ascii=False,indent=2),'AgroLens_records.json','application/json')
        st.caption('Photos and latest PDF remain session-only. This is a single-user local workspace.')
    elif page=='Disease Atlas':
        ui.page_header('Disease Atlas','Explore supported conditions and compare characteristic symptoms.','KNOWLEDGE LIBRARY')
        crop=st.selectbox('Crop',crops,key='atlas_crop'); query=st.text_input('Search conditions or symptoms',key='atlas_query').casefold()
        for key,info in library.items():
            if info['crop']!=crop or query not in json.dumps(info,ensure_ascii=False).casefold():continue
            with st.expander(info['title']+' · '+info['category']):
                st.write(info['summary']);st.caption(info['pathogen'])
                for heading,field in [('Symptoms','symptoms'),('Favorable conditions','favorable_conditions'),('Care guidance','suggestions')]:
                    st.markdown('**'+heading+'**');st.markdown('\n'.join('- '+x for x in info[field]))
                st.info(info['follow_up'])
        st.caption('See the Toolkit for side-by-side comparisons. This atlas contains text references, not verified disease photographs.')
    elif page=='Insights':
        ui.page_header('Insights','Explore actual saved assessment activity, not estimated disease prevalence.','ACTIVITY ANALYTICS')
        scans=st.session_state.get('assessments',[])
        rows=[dict(date=a['time'],crop=a['crop'],condition=readable(x['result']['label']),score=x['result']['confidence'],uncertain=x['result']['uncertain']) for a in scans for x in a['results']]
        a,b,c=st.columns(3);a.metric('Saved assessments',len(scans));b.metric('Photos assessed',len(rows));c.metric('Uncertainty flags',sum(x['uncertain'] for x in rows))
        if rows:
            df=pd.DataFrame(rows); counts=df.groupby('crop').size().reset_index(name='Photos');st.plotly_chart(px.bar(counts,x='crop',y='Photos',color_discrete_sequence=['#73ae83']),use_container_width=True)
            st.dataframe(df,use_container_width=True,hide_index=True);st.download_button('Export assessment history (CSV)',df.to_csv(index=False),'AgroLens_history.csv','text/csv')
        else:st.info('Your analytics will appear after your first assessment.')
    elif page=='Field Outlook':
        ui.page_header('Field Outlook','Seven-day weather outlook for planning inspections.','WEATHER INTELLIGENCE')
        city=st.text_input('Town or city',placeholder='Enter your town')
        if st.button('Get forecast',type='primary',disabled=not city.strip()):
            try:
                r=requests.get('https://geocoding-api.open-meteo.com/v1/search',params={'name':city,'count':1},timeout=12);r.raise_for_status();places=r.json().get('results',[])
                if not places:raise ValueError('Town not found')
                p=places[0];r=requests.get('https://api.open-meteo.com/v1/forecast',params={'latitude':p['latitude'],'longitude':p['longitude'],'daily':'temperature_2m_max,temperature_2m_min,precipitation_sum','timezone':'auto','forecast_days':7},timeout=12);r.raise_for_status();st.session_state['outlook']=(p,r.json()['daily'])
            except Exception as e:st.session_state.pop('outlook',None);st.error('Forecast unavailable: '+str(e))
        if 'outlook' in st.session_state:
            p,d=st.session_state['outlook'];st.subheader(', '.join(str(p[k]) for k in ('name','admin1','country') if p.get(k)));df=pd.DataFrame(d);st.plotly_chart(px.line(df,x='time',y=['temperature_2m_max','temperature_2m_min'],labels={'value':'Temperature (°C)','time':'Date'}),use_container_width=True);st.plotly_chart(px.bar(df,x='time',y='precipitation_sum',labels={'precipitation_sum':'Rain (mm)','time':'Date'}),use_container_width=True)
            if any(v is not None and v>0 for v in d['precipitation_sum']):st.info('Rain is forecast on some days. Consider checking foliage after wet periods and recording symptoms.')
            else:st.info('No rain indicated in this forecast. Continue routine inspections.')
        st.caption('Source: Open-Meteo. Forecasts are not validated disease-risk predictions. City lookup sends your entered town to an external service.')

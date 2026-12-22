#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import plotly_express as px


# In[3]:


df = pd.read_csv("CO2éco.csv", encoding = "unicode_escape")


# In[4]:


print(df.shape)


# In[5]:


print(df.head())


# In[6]:


print(df.info())


# In[7]:


print(df.describe())


# In[8]:


df = df.loc[df['value'] > 0]


# In[10]:


df.describe()


# In[11]:


asia = df[df['country_name'].str.contains('Asia')]['country_name'].unique()
europe = df[df['country_name'].str.contains('Euro')]['country_name'].unique()
caribbean = df[df['country_name'].str.contains('Caribbean')]['country_name'].unique()
africa = df[df['country_name'].str.contains('Africa')]['country_name'].unique()
africa = africa[africa != 'South Africa']

demographic = df[df['country_name'].str.contains('demo')]['country_name'].unique()
ida = df[df['country_name'].str.contains('IDA')]['country_name'].unique()
ibrd = df[df['country_name'].str.contains('IBRD')]['country_name'].unique()

income = df[df['country_name'].str.contains('income')]['country_name'].unique()


other_regions = ['World', 'Europe', 'North America', 'South Asia', 'OECD members', 'Euro area', 'Arab World', 'Heavily indebted poor countries (HIPC)',
          'Small states','Other small states' , 'Fragile and conflict affected situations', 'Least developed countries: UN classification', 
          'Pacific island small states']

country_groups = np.concatenate((asia, europe, caribbean, africa, demographic, ida, ibrd,income, other_regions))

df_country = df.query("country_name not in @country_groups").copy() 


# In[12]:


fig = px.choropleth(df_country, locations="country_code",
                    animation_frame="year", animation_group="country_name",
                    color="value", 
                    hover_name="country_name",
                    hover_data=['year', 'country_name', 'value'],
                    color_continuous_scale=px.colors.sequential.dense)
fig.show()


# In[13]:


country = 'World'  

country_emissions = df[df['country_name'] == country].sort_values('year')


plt.figure(figsize=(10, 6))
sns.lineplot(x=country_emissions['year'], y=country_emissions['value'])
plt.xlabel('Year')
plt.ylabel('CO2 Emissions (kt)')
plt.title(f'CO2 Emissions Trend for {country}')
plt.show()


# In[15]:


country = 'Algeria' 

country_emissions = df[df['country_name'] == country].sort_values('year')


plt.figure(figsize=(10, 6))
sns.lineplot(x=country_emissions['year'], y=country_emissions['value'])
plt.xlabel('Year')
plt.ylabel('CO2 Emissions (kt)')
plt.title(f'CO2 Emissions for {country}')
plt.show()


# In[16]:


countries = ['United States', 'China','Russian Federation']

df_country['country_category'] = np.where(df_country['country_name'].isin(countries), df_country['country_name'], 'Other')

df_country_10 = df_country.groupby(['year','country_category'], as_index=False)['value'].sum().copy()


# In[17]:


px.area(df_country_10, x='year', y='value', line_group='country_category', color='country_category',
                  
                labels={
                     "value": "CO2 Emissions",
                     "year": "Year",
                     "country_name": "Country"
                 },
              title = 'Annual CO2 Emissions, by Country',
       template="simple_white")


# In[20]:


countries = ['United States', 'China', 'Russian Federation']


df_country_10 = df_country[df_country['country_name'].isin(countries)]

df_country_10 = df_country_10.groupby(['year', 'country_name'], as_index=False)['value'].sum()


# In[22]:


df_country_10 = df_country[df_country['country_name'].isin(countries)]

fig = px.area(df_country_10, x='year', y='value', line_group='country_name', color='country_name',
              labels={"value": "CO2 Emissions", "year": "Year", "country_name": "Country"},
              title='Annual CO2 Emissions, by Country',
              template="simple_white")

fig.show()


# In[23]:


px.area(df_country_10, x='year', y='value', line_group='country_category', color='country_category', groupnorm='percent',
                
                labels={
                     "value": "CO2 Emissions",
                     "year": "Year",
                     "country_category": "Country"
                 },
              title = 'Percent of CO2 Emissions, by Country',
       template="simple_white")


# In[25]:


fig = px.line(df[df.country_name.isin(['United States', 'China', 'Russian Federation'])], x='year', y='value', color='country_name', 
              labels={
                     "value": "CO2 Emissions",
                     "year": "Year",
                     "country_name": "Country"
                 },
              title = 'Annual CO2 Emissions, by Country',
              template="simple_white")

# Drop in Russia's CO2
fig.add_annotation(
    x=1985, 
    y=1e+7,
    text='Chute du mur de Berlin ',
    yanchor='bottom', 
    font=dict(size=12, color="darkorange")
    , align="left",
    showarrow=False
    ,)

# Increase in China's CO2
fig.add_annotation(
    x=2009, 
    y=1.1e+7,
    text='China Entre a l\'OMC',
    yanchor='bottom', 
    font=dict(size=12, color="blue")
    , align="left",
    showarrow=False
    ,)

fig.update_layout(shapes=
                  [dict(type= 'line',
                        yref= 'paper', y0= 0, y1= 1,
                        xref= 'x', x0=1989, x1=1989,
                        line=dict(color="orange",
                                  width=3,
                                  dash="dot")),
                   dict(type= 'line',
                        yref= 'paper', y0= 0, y1= 1,
                        xref= 'x', x0=2001, x1=2001,
                        line=dict(color="blue",
                                  width=3,
                                  dash="dot"))
                  ]
                 )


# In[26]:


from sklearn.linear_model import LinearRegression
# Supposons que df_country est votre DataFrame de données pour un pays spécifique
df_usa = df_country[df_country['country_name'] == 'Algeria']

# Sélection des colonnes pertinentes
X = df_usa['year'].values.reshape(-1, 1)  # Années en tant que variable indépendante
y = df_usa['value'].values.reshape(-1, 1)  # Émissions de CO2 en tant que variable dépendante

# Initialisation et ajustement du modèle de régression linéaire
model = LinearRegression()
model.fit(X, y)

# Prédiction des émissions de CO2 avec le modèle ajusté
predictions = model.predict(X)

# Tracé du modèle de régression linéaire
plt.scatter(X, y, label='Données réelles')
plt.plot(X, predictions, color='red', linewidth=2, label='Régression linéaire')
plt.xlabel('Année')
plt.ylabel('Émissions de CO2')
plt.title('Régression linéaire des émissions de CO2 en Algerie au fil du temps')
plt.legend()
plt.show()


# In[30]:


co2 = pd.read_csv("CO2éco.csv", encoding = "unicode_escape")
co2.groupby('country_name')['value'].sum().reset_index().set_index('country_name').sort_values('value',ascending= False).head(10)


# In[31]:


asia = co2[co2['country_name'].str.contains('Asia')]['country_name'].unique()
caribbean = co2[co2['country_name'].str.contains('Caribbean')]['country_name'].unique()
africa = co2[co2['country_name'].str.contains('Africa')]['country_name'].unique()
africa = africa[africa != 'South Africa']
europe = co2[co2['country_name'].str.contains('Euro')]['country_name'].unique()
North_America = co2[co2['country_name'].str.contains('North America')]['country_name'].unique()


# In[32]:


demographic = co2[co2['country_name'].str.contains('demo')]['country_name'].unique()


# In[33]:


income = co2[co2['country_name'].str.contains('income')]['country_name'].unique()
ida = co2[co2['country_name'].str.contains('IDA')]['country_name'].unique()
ibrd = co2[co2['country_name'].str.contains('IBRD')]['country_name'].unique()


# In[34]:


other_regions = ['World', 'Europe', 'South Asia', 'OECD members', 'Euro area', 'Arab World', 'Heavily indebted poor countries (HIPC)','Small states','Other small states' , 'Fragile and conflict affected situations', 'Least developed countries: UN classification', 'Pacific island small states']
groups = np.concatenate((asia, europe, caribbean, africa, demographic, ida, ibrd,income, other_regions))
co2_countries= co2.query("country_name not in @groups").copy()


# In[35]:


usa = co2_countries[co2_countries['country_name']=='United States']
russia = co2_countries[co2_countries['country_name']=='Russian Federation']
china = co2_countries[co2_countries['country_name']=='China']
plt.plot(usa.groupby('year')['value'].sum().reset_index().set_index('year'),color = 'green',label = 'usa')
plt.plot(russia.groupby('year')['value'].sum().reset_index().set_index('year'),color = 'red',label = 'russia')
plt.plot(china.groupby('year')['value'].sum().reset_index().set_index('year'),color = 'black',label = 'china')
plt.legend(loc = 'best')


# In[36]:


data = co2_countries.groupby('country_name')['value'].sum().reset_index()
sns.barplot(data= data[data['country_name'].isin(['United States', 'China', 'Russian Federation'])],x= 'country_name',y='value')


# In[ ]:





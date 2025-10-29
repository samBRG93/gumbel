import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt

from scipy.stats import gumbel_r

file_path = "79865GW_BozenEisenbahn_Bolzanoferrovia_W.ABST_Day.Mean.Abs.csv"


def process_data():
    df = pd.read_csv(file_path, sep=';', decimal=',', parse_dates=[[0, 1]],
                     dayfirst=True, encoding='utf-8',
                     na_values=['', 'NaN'])
    df.rename(columns={'Date_Hour': 'datetime', 'SkirtHeight': 'skirt_height_m'}, inplace=True)
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    df['year'] = pd.DatetimeIndex(df['datetime']).year
    df['skirt_height_m'] = pd.to_numeric(
        df['skirt_height_m'].astype(str).str.replace(',', '.', regex=False),
        errors='coerce'
    )
    df.loc[df['skirt_height_m'] == '---', 'skirt_height_m'] = df['skirt_height_m'].mean()
    df.loc[df['skirt_height_m'].isna(), 'skirt_height_m'] = df['skirt_height_m'].mean()
    df = df.set_index('datetime').sort_index()

    df_aggr = df.groupby('year')['skirt_height_m'].max().reset_index(name='Hmax')
    return df_aggr


def gumbel_prob_distribution(alpha, beta, h_max):
    y = alpha * (h_max - beta)
    return math.exp(-math.exp(-y))


df = process_data()
loc, scale = gumbel_r.fit(df['Hmax'])
range_hmax = np.linspace(min(df['Hmax']), max(df['Hmax']), 100)

pdf = gumbel_r.pdf(range_hmax, loc=loc, scale=scale)
plt.plot(range_hmax, pdf)
plt.hist(df['Hmax'], bins=7, density=True)
plt.ylabel('Probability')
plt.xlabel('H Values')
plt.savefig('gumbel_pdf.png')
plt.close()

# plot cdf empirical vs theoretical
cdf = gumbel_r.cdf(range_hmax, loc=loc, scale=scale)

# # Plot empirico vs teorico
sorted_data = np.sort(df['Hmax'])
n = len(sorted_data)
# Probabilità empirica (plotting position)
# p_emp = (np.arange(1, n+1) - 0.44) / (n + 0.12)
p_emp = (np.arange(1, n + 1) - 0.5) / n
x_theo = np.linspace(min(sorted_data), max(sorted_data), 100)
p_theo = gumbel_r.cdf(x_theo, loc=loc, scale=scale)

plt.plot(sorted_data, -np.log(-np.log(p_emp)), 'o', label='Dati osservati')
plt.plot(x_theo, -np.log(-np.log(p_theo)), 'r-', label='Gumbel teorica')
plt.xlabel('Altezza massima [m]')
plt.ylabel('-ln(-ln(F))')
plt.legend()
plt.title('Verifica grafica del fit Gumbel')
plt.savefig('gumbel_cdf.png')
plt.close()

h_range = np.linspace(240, 260, 100)
cdf_h_range_theo = gumbel_r.cdf(h_range, loc=loc, scale=scale)
t = 1 / (1 - cdf_h_range_theo)

plt.plot(h_range, t, 'r-', label='tempo di ritorno')
plt.xlabel('Altezza massima [m]')
plt.ylabel('Anni')
plt.legend()
plt.title('Tempo di ritorno')
plt.savefig('tempo_di_ritorno.png')
plt.close()

t_range = np.linspace(1, 300, 300)
h = gumbel_r.ppf(1 - 1 / t_range, loc=loc, scale=scale)

plt.figure(figsize=(8, 5))
plt.plot(t_range, h, 'r-')
plt.grid(True, alpha=0.5)
plt.xlabel('Tempo di ritorno [anni]', labelpad=10, size=12)
plt.ylabel('Altezza massima [m]', labelpad=10, size=12)
plt.xticks((10, 30, 50, 100, 200, 300))
plt.yticks(
    ticks=(round(h[9], 2), round(h[29], 2), round(h[49], 2), round(h[99], 2), round(h[199], 2), round(h[299], 2))
)
plt.legend()
plt.title('Altezza massima', size=16)
plt.savefig('tempo_di_ritorno_anni.png')
plt.close()

print(h[-1])

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pandas.plotting import register_matplotlib_converters
register_matplotlib_converters()
import numpy as np
from datetime import datetime, timedelta
from statsmodels.tsa.seasonal import STL
from matplotlib.colors import ListedColormap
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle

# Import data (Make sure to parse dates. Consider setting index column to 'date'.)
df = pd.read_csv('fcc-forum-pageviews.csv', parse_dates=['date'], index_col='date')

print(df.head())

# Clean data
df = df[(df['value'] >= df['value'].quantile(0.025)) & (df['value'] <= df['value'].quantile(0.975))]

def draw_line_plot():
    # Draw line plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plotting the data
    ax.plot(df.index, df['value'], color='red', linewidth=1)
    
    # Setting title and labels
    ax.set_title('Daily freeCodeCamp Forum Page Views 5/2016-12/2019')
    ax.set_xlabel('Date')
    ax.set_ylabel('Page Views')
    
    # Save image and return fig (don't change this part)
    fig.savefig('line_plot.png')
    return fig

def draw_bar_plot():
    # Copy and modify data for monthly bar plot
    df_bar = df.copy()
    
    df_bar['year'] = df_bar.index.year
    df_bar['month'] = df_bar.index.month_name()
    
    df_bar['month'] = pd.Categorical(df_bar['month'], categories=['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'], ordered=True)

    
    df_pivot = df_bar.groupby(['year', 'month'])['value'].mean().unstack()

    # Draw bar plot
    fig = df_pivot.plot(kind='bar', figsize=(12, 6)).figure
    
    # Set title and labels
    plt.title('Average Daily Page Views per Month')
    plt.xlabel('Years')
    plt.ylabel('Average Page Views')

    # Save image and return fig (don't change this part)
    fig.savefig('bar_plot.png')
    return fig

def draw_box_plot():
    # Prepare data for box plots (this part is done!)
    df_box = df.copy()
    df_box.reset_index(inplace=True)
    df_box['year'] = [d.year for d in df_box.date]
    df_box['month'] = [d.strftime('%b') for d in df_box.date]
    
    df_box['value'] = df_box['value'].astype(np.float64)

    # Draw box plots (using Seaborn)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Year-wise Box Plot
    sns.boxplot(x="year", y="value", data=df_box, ax=axes[0])
    axes[0].set_title('Year-wise Box Plot (Trend)')
    axes[0].set_xlabel('Year')
    axes[0].set_ylabel('Page Views')
    
    # Month-wise Box Plot
    sns.boxplot(x="month", y="value", data=df_box, ax=axes[1], order=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    axes[1].set_title('Month-wise Box Plot (Seasonality)')
    axes[1].set_xlabel('Month')
    axes[1].set_ylabel('Page Views')

    # Save image and return fig (don't change this part)
    fig.savefig('box_plot.png')
    return fig

def draw_radial_ripple_plot():
    """
    流量径向涟漪图
    极坐标呈现，中心为年初，外圈为年末，半径表征流量大小，颜色区分季节
    """
    df_radial = df.copy()
    df_radial['day_of_year'] = df_radial.index.dayofyear
    df_radial['year'] = df_radial.index.year
    df_radial['month'] = df_radial.index.month
    
    def get_season(month):
        if month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        elif month in [9, 10, 11]:
            return 'Autumn'
        else:
            return 'Winter'
    
    df_radial['season'] = df_radial['month'].apply(get_season)
    
    season_colors = {
        'Spring': '#4CAF50',
        'Summer': '#FF9800',
        'Autumn': '#795548',
        'Winter': '#2196F3'
    }
    
    fig, ax = plt.subplots(figsize=(14, 14), subplot_kw={'projection': 'polar'})
    
    unique_years = sorted(df_radial['year'].unique())
    year_normalizer = {year: i / len(unique_years) for i, year in enumerate(unique_years)}
    
    value_min = df_radial['value'].min()
    value_max = df_radial['value'].max()
    
    for season in ['Winter', 'Spring', 'Summer', 'Autumn']:
        season_data = df_radial[df_radial['season'] == season]
        
        for year in unique_years:
            year_data = season_data[season_data['year'] == year]
            if len(year_data) == 0:
                continue
            
            theta = (year_data['day_of_year'] / 365) * 2 * np.pi
            base_radius = year_normalizer[year] + 0.1
            value_scaled = (year_data['value'] - value_min) / (value_max - value_min)
            r = base_radius + (value_scaled * 0.2)
            
            ax.scatter(
                theta, r,
                c=season_colors[season],
                alpha=0.7,
                s=20 + (value_scaled * 50),
                label=f'{season} {year}' if season == 'Winter' else "",
                edgecolors='white',
                linewidth=0.5
            )
    
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(1)
    
    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    month_angles = np.linspace(0, 2*np.pi, 12, endpoint=False)
    ax.set_xticks(month_angles)
    ax.set_xticklabels(month_labels, fontsize=12, fontweight='bold')
    
    n_years = len(unique_years)
    yticks = [year_normalizer[year] + 0.1 for year in unique_years]
    ax.set_yticks(yticks)
    ax.set_yticklabels(unique_years, fontsize=10)
    ax.set_rlim(0, 1.2)
    
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=season_colors['Spring'],
                   markersize=10, label='Spring (Mar-May)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=season_colors['Summer'],
                   markersize=10, label='Summer (Jun-Aug)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=season_colors['Autumn'],
                   markersize=10, label='Autumn (Sep-Nov)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=season_colors['Winter'],
                   markersize=10, label='Winter (Dec-Feb)')
    ]
    
    ax.legend(handles=legend_elements, loc='upper right',
             bbox_to_anchor=(1.3, 1.1), fontsize=12, title='Seasons')
    
    ax.set_title(
        'Page Views Radial Ripple Plot\nCenter: Early Year, Outer: Late Year\nRadius: Page View Volume, Color: Season',
        fontsize=14, pad=20, fontweight='bold'
    )
    
    plt.tight_layout()
    fig.savefig('radial_ripple_plot.png', dpi=150, bbox_inches='tight')
    return fig

def draw_calendar_mosaic_plot():
    """
    年度日历时间块马赛克图
    按每日流量颜色深浅与方块大小编码拼接而成
    """
    df_cal = df.copy()
    df_cal['year'] = df_cal.index.year
    df_cal['month'] = df_cal.index.month
    df_cal['day'] = df_cal.index.day
    df_cal['weekday'] = df_cal.index.dayofweek
    df_cal['week'] = df_cal.index.isocalendar().week
    
    value_min = df_cal['value'].min()
    value_max = df_cal['value'].max()
    
    def normalize_value(val):
        return (val - value_min) / (value_max - value_min)
    
    unique_years = sorted(df_cal['year'].unique())
    n_years = len(unique_years)
    
    fig, axes = plt.subplots(n_years, 1, figsize=(18, 5 * n_years))
    if n_years == 1:
        axes = [axes]
    
    for idx, year in enumerate(unique_years):
        ax = axes[idx]
        year_data = df_cal[df_cal['year'] == year].copy()
        
        year_start = pd.Timestamp(year=year, month=1, day=1)
        year_start_weekday = year_start.dayofweek
        
        for _, row in year_data.iterrows():
            date = row.name
            day_of_year = date.dayofyear
            week = ((day_of_year + year_start_weekday - 1) // 7)
            weekday = date.dayofweek
            
            norm_val = normalize_value(row['value'])
            
            size_factor = 0.2 + (norm_val * 0.6)
            
            color = plt.cm.YlOrRd(norm_val)
            
            rect = Rectangle(
                (week - size_factor/2, weekday - size_factor/2),
                size_factor, size_factor,
                facecolor=color,
                edgecolor='white',
                linewidth=0.5,
                alpha=0.9
            )
            ax.add_patch(rect)
            
            if norm_val > 0.8:
                ax.text(week, weekday, f"{int(row['value']/1000)}K",
                       ha='center', va='center', fontsize=7, color='white',
                       fontweight='bold')
        
        ax.set_xlim(-1, 54)
        ax.set_ylim(-0.5, 6.5)
        
        ax.set_yticks(np.arange(7))
        ax.set_yticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
        
        month_positions = []
        month_labels = []
        for month in range(1, 13):
            month_start = pd.Timestamp(year=year, month=month, day=1)
            day_of_year = month_start.dayofyear
            week = ((day_of_year + year_start_weekday - 1) // 7)
            month_positions.append(week)
            month_labels.append(month_start.strftime('%b'))
        
        ax.set_xticks(month_positions)
        ax.set_xticklabels(month_labels)
        
        ax.set_title(f'Calendar Mosaic - {year}\nBlock Size & Color: Page View Volume',
                    fontsize=14, fontweight='bold', pad=15)
        
        ax.grid(True, alpha=0.3, linestyle='-', color='lightgray')
        ax.set_aspect('equal')
    
    sm = plt.cm.ScalarMappable(cmap='YlOrRd', norm=plt.Normalize(vmin=value_min, vmax=value_max))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation='vertical', fraction=0.02, pad=0.02)
    cbar.set_label('Page Views', fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    
    plt.tight_layout()
    fig.savefig('calendar_mosaic_plot.png', dpi=150, bbox_inches='tight')
    return fig

def draw_peak_valley_chord_plot():
    """
    流量峰谷弦图
    用于展示月份间流量传导关联关系
    """
    df_chord = df.copy()
    df_chord['year'] = df_chord.index.year
    df_chord['month'] = df_chord.index.month
    
    monthly_avg = df_chord.groupby(['year', 'month'])['value'].mean().reset_index()
    monthly_avg = monthly_avg.sort_values(['year', 'month'])
    
    monthly_avg['prev_value'] = monthly_avg['value'].shift(1)
    monthly_avg['change'] = monthly_avg['value'] - monthly_avg['prev_value']
    monthly_avg['change_pct'] = monthly_avg['change'] / monthly_avg['prev_value'].abs()
    
    monthly_avg = monthly_avg.dropna()
    
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    n_months = 12
    
    fig, ax = plt.subplots(figsize=(14, 14))
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect('equal')
    
    angles = np.linspace(0, 2 * np.pi, n_months, endpoint=False)
    radius = 1.0
    
    node_positions = {i+1: (radius * np.cos(angle), radius * np.sin(angle)) 
                      for i, angle in enumerate(angles)}
    
    monthly_stats = monthly_avg.groupby('month')['value'].mean()
    max_monthly = monthly_stats.max()
    min_monthly = monthly_stats.min()
    
    for month in range(1, 13):
        x, y = node_positions[month]
        
        norm_val = (monthly_stats[month] - min_monthly) / (max_monthly - min_monthly)
        node_size = 300 + (norm_val * 1500)
        
        color = plt.cm.viridis(norm_val)
        
        ax.scatter(x, y, s=node_size, color=color, alpha=0.8,
                  edgecolors='darkgray', linewidth=2, zorder=10)
        
        label_x = 1.15 * np.cos(angles[month-1])
        label_y = 1.15 * np.sin(angles[month-1])
        
        ax.text(label_x, label_y, month_names[month-1],
               ha='center', va='center', fontsize=12, fontweight='bold',
               bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=2))
        
        avg_views = int(monthly_stats[month])
        ax.text(x, y - 0.08, f"{avg_views:,}",
               ha='center', va='top', fontsize=9, color='darkslateblue', fontweight='bold')
    
    for _, row in monthly_avg.iterrows():
        from_month = int(row['month']) if row['month'] > 1 else 12
        to_month = int(row['month'])
        
        x1, y1 = node_positions[from_month]
        x2, y2 = node_positions[to_month]
        
        if from_month == to_month:
            continue
        
        change_pct = row['change_pct']
        abs_change = abs(change_pct)
        
        line_width = 0.5 + (abs_change * 8)
        
        if change_pct > 0:
            color = '#FF5722'
            linestyle = '-'
        else:
            color = '#009688'
            linestyle = '--'
        
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        ctrl_offset = 0.3 * np.sign(np.cross([x2-x1, y2-y1], [mid_x, mid_y]))
        
        from matplotlib.patches import FancyArrowPatch
        arrow = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={ctrl_offset}",
            color=color,
            linewidth=line_width,
            alpha=0.4,
            arrowstyle='->,head_width=0.04,head_length=0.06',
            zorder=1
        )
        ax.add_patch(arrow)
    
    legend_elements = [
        plt.Line2D([0], [0], color='#FF5722', linewidth=3, label='Increase from Previous Month'),
        plt.Line2D([0], [0], color='#009688', linewidth=3, linestyle='--', label='Decrease from Previous Month')
    ]
    
    ax.legend(handles=legend_elements, loc='lower center',
             bbox_to_anchor=(0.5, -0.12), fontsize=11, ncol=2)
    
    ax.set_title(
        'Page Views Peak-Valley Chord Diagram\n'
        'Nodes: Monthly Average (Size = Volume, Color = Relative Value)\n'
        'Arrows: Month-to-Month Flow (Width = Change Magnitude, Color = Direction)',
        fontsize=14, fontweight='bold', pad=20
    )
    
    ax.axis('off')
    
    plt.tight_layout()
    fig.savefig('peak_valley_chord_plot.png', dpi=150, bbox_inches='tight')
    return fig

def draw_stl_decomposition_plot():
    """
    STL时序分解可视化
    将流量拆分为趋势项、季节项、残差项并生成三张子图
    """
    df_stl = df.copy()
    
    daily_data = df_stl['value'].resample('D').mean()
    daily_data = daily_data.interpolate()
    
    period = 365
    if len(daily_data) < 2 * period:
        period = 7
    
    try:
        stl = STL(daily_data, period=period, robust=True)
        result = stl.fit()
    except Exception as e:
        print(f"STL decomposition error: {e}")
        monthly_data = df_stl['value'].resample('M').mean()
        monthly_data = monthly_data.interpolate()
        if len(monthly_data) >= 24:
            stl = STL(monthly_data, period=12, robust=True)
            result = stl.fit()
        else:
            from statsmodels.tsa.seasonal import seasonal_decompose
            result = seasonal_decompose(daily_data, period=7, extrapolate_trend='freq')
    
    fig, axes = plt.subplots(4, 1, figsize=(16, 14), sharex=True)
    
    observed = result.observed
    trend = result.trend
    seasonal = result.seasonal
    residual = result.resid
    
    ax1 = axes[0]
    ax1.plot(observed.index, observed.values, color='#2C3E50', linewidth=1.5)
    ax1.set_ylabel('Page Views', fontsize=12)
    ax1.set_title('STL Time Series Decomposition - Page Views',
                 fontsize=16, fontweight='bold', pad=20)
    ax1.text(0.02, 0.95, 'Observed', transform=ax1.transAxes,
            fontsize=14, fontweight='bold', verticalalignment='top')
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    ax2.plot(trend.index, trend.values, color='#E74C3C', linewidth=2.5)
    ax2.fill_between(trend.index, trend.values, alpha=0.2, color='#E74C3C')
    ax2.set_ylabel('Trend Component', fontsize=12)
    ax2.text(0.02, 0.95, 'Trend', transform=ax2.transAxes,
            fontsize=14, fontweight='bold', verticalalignment='top', color='#E74C3C')
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[2]
    ax3.plot(seasonal.index, seasonal.values, color='#3498DB', linewidth=1.5)
    ax3.fill_between(seasonal.index, seasonal.values, alpha=0.2, color='#3498DB')
    ax3.set_ylabel('Seasonal Component', fontsize=12)
    ax3.text(0.02, 0.95, 'Seasonal', transform=ax3.transAxes,
            fontsize=14, fontweight='bold', verticalalignment='top', color='#3498DB')
    ax3.grid(True, alpha=0.3)
    
    ax4 = axes[3]
    colors = ['#27AE60' if x >= 0 else '#E67E22' for x in residual.values]
    ax4.bar(residual.index, residual.values, color=colors, width=1.0, alpha=0.7)
    ax4.axhline(y=0, color='#2C3E50', linestyle='-', linewidth=1)
    ax4.set_ylabel('Residual Component', fontsize=12)
    ax4.set_xlabel('Date', fontsize=12)
    ax4.text(0.02, 0.95, 'Residual (Noise)', transform=ax4.transAxes,
            fontsize=14, fontweight='bold', verticalalignment='top')
    ax4.grid(True, alpha=0.3)
    
    legend_elements = [
        plt.Line2D([0], [0], color='#E74C3C', linewidth=3, label='Trend Component'),
        plt.Line2D([0], [0], color='#3498DB', linewidth=3, label='Seasonal Component'),
        plt.Line2D([0], [0], color='#27AE60', linewidth=3, label='Positive Residual'),
        plt.Line2D([0], [0], color='#E67E22', linewidth=3, label='Negative Residual')
    ]
    
    fig.legend(handles=legend_elements, loc='upper right',
              bbox_to_anchor=(0.95, 0.92), fontsize=11)
    
    plt.gcf().autofmt_xdate()
    
    stats_text = f"Data Range: {observed.index.min().strftime('%Y-%m-%d')} to {observed.index.max().strftime('%Y-%m-%d')}\n"
    stats_text += f"Total Observations: {len(observed)}\n"
    stats_text += f"Decomposition Period: {period} days"
    
    fig.text(0.02, 0.02, stats_text, fontsize=10,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='lightgray', pad=5))
    
    plt.tight_layout()
    fig.savefig('stl_decomposition_plot.png', dpi=150, bbox_inches='tight')
    return fig

def draw_holiday_effect_plot():
    """
    节假日效应量化图
    自动匹配法定节假日与论坛活动日、计算流量增益系数
    以带标注柱状图呈现节日流量影响效果
    """
    df_holiday = df.copy()
    
    holidays = {
        '2016-01-01': {'name': "New Year's Day", 'type': 'Legal Holiday'},
        '2016-02-08': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2016-02-09': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2016-02-10': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2016-04-04': {'name': "Qingming Festival", 'type': 'Legal Holiday'},
        '2016-05-01': {'name': "Labor Day", 'type': 'Legal Holiday'},
        '2016-06-09': {'name': "Dragon Boat Festival", 'type': 'Legal Holiday'},
        '2016-06-10': {'name': "Dragon Boat Festival", 'type': 'Legal Holiday'},
        '2016-09-15': {'name': "Mid-Autumn Festival", 'type': 'Legal Holiday'},
        '2016-09-16': {'name': "Mid-Autumn Festival", 'type': 'Legal Holiday'},
        '2016-10-01': {'name': "National Day", 'type': 'Legal Holiday'},
        '2016-10-02': {'name': "National Day", 'type': 'Legal Holiday'},
        '2016-10-03': {'name': "National Day", 'type': 'Legal Holiday'},
        '2016-10-04': {'name': "National Day", 'type': 'Legal Holiday'},
        '2016-10-05': {'name': "National Day", 'type': 'Legal Holiday'},
        '2016-10-06': {'name': "National Day", 'type': 'Legal Holiday'},
        '2016-10-07': {'name': "National Day", 'type': 'Legal Holiday'},
        '2016-11-11': {'name': "Singles' Day Event", 'type': 'Forum Event'},
        '2016-11-24': {'name': "Thanksgiving", 'type': 'Forum Event'},
        
        '2017-01-01': {'name': "New Year's Day", 'type': 'Legal Holiday'},
        '2017-01-27': {'name': "Chinese New Year Eve", 'type': 'Legal Holiday'},
        '2017-01-28': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2017-01-29': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2017-01-30': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2017-01-31': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2017-02-01': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2017-02-02': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2017-04-04': {'name': "Qingming Festival", 'type': 'Legal Holiday'},
        '2017-05-01': {'name': "Labor Day", 'type': 'Legal Holiday'},
        '2017-05-29': {'name': "Dragon Boat Festival", 'type': 'Legal Holiday'},
        '2017-05-30': {'name': "Dragon Boat Festival", 'type': 'Legal Holiday'},
        '2017-10-01': {'name': "National Day", 'type': 'Legal Holiday'},
        '2017-10-02': {'name': "National Day", 'type': 'Legal Holiday'},
        '2017-10-03': {'name': "National Day", 'type': 'Legal Holiday'},
        '2017-10-04': {'name': "National Day/Mid-Autumn", 'type': 'Legal Holiday'},
        '2017-10-05': {'name': "National Day", 'type': 'Legal Holiday'},
        '2017-10-06': {'name': "National Day", 'type': 'Legal Holiday'},
        '2017-10-07': {'name': "National Day", 'type': 'Legal Holiday'},
        '2017-10-08': {'name': "National Day", 'type': 'Legal Holiday'},
        '2017-11-11': {'name': "Singles' Day Event", 'type': 'Forum Event'},
        '2017-11-23': {'name': "Thanksgiving", 'type': 'Forum Event'},
        '2017-12-25': {'name': "Christmas", 'type': 'Forum Event'},
        
        '2018-01-01': {'name': "New Year's Day", 'type': 'Legal Holiday'},
        '2018-02-15': {'name': "Chinese New Year Eve", 'type': 'Legal Holiday'},
        '2018-02-16': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2018-02-17': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2018-02-18': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2018-02-19': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2018-02-20': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2018-02-21': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2018-04-05': {'name': "Qingming Festival", 'type': 'Legal Holiday'},
        '2018-04-06': {'name': "Qingming Festival", 'type': 'Legal Holiday'},
        '2018-04-07': {'name': "Qingming Festival", 'type': 'Legal Holiday'},
        '2018-04-29': {'name': "Labor Day", 'type': 'Legal Holiday'},
        '2018-04-30': {'name': "Labor Day", 'type': 'Legal Holiday'},
        '2018-05-01': {'name': "Labor Day", 'type': 'Legal Holiday'},
        '2018-06-18': {'name': "Dragon Boat Festival", 'type': 'Legal Holiday'},
        '2018-06-17': {'name': "Dragon Boat Festival", 'type': 'Legal Holiday'},
        '2018-06-16': {'name': "Dragon Boat Festival", 'type': 'Legal Holiday'},
        '2018-09-24': {'name': "Mid-Autumn Festival", 'type': 'Legal Holiday'},
        '2018-09-23': {'name': "Mid-Autumn Festival", 'type': 'Legal Holiday'},
        '2018-09-22': {'name': "Mid-Autumn Festival", 'type': 'Legal Holiday'},
        '2018-10-01': {'name': "National Day", 'type': 'Legal Holiday'},
        '2018-10-02': {'name': "National Day", 'type': 'Legal Holiday'},
        '2018-10-03': {'name': "National Day", 'type': 'Legal Holiday'},
        '2018-10-04': {'name': "National Day", 'type': 'Legal Holiday'},
        '2018-10-05': {'name': "National Day", 'type': 'Legal Holiday'},
        '2018-10-06': {'name': "National Day", 'type': 'Legal Holiday'},
        '2018-10-07': {'name': "National Day", 'type': 'Legal Holiday'},
        '2018-11-11': {'name': "Singles' Day Event", 'type': 'Forum Event'},
        '2018-11-22': {'name': "Thanksgiving", 'type': 'Forum Event'},
        '2018-12-25': {'name': "Christmas", 'type': 'Forum Event'},
        
        '2019-01-01': {'name': "New Year's Day", 'type': 'Legal Holiday'},
        '2019-02-04': {'name': "Chinese New Year Eve", 'type': 'Legal Holiday'},
        '2019-02-05': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2019-02-06': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2019-02-07': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2019-02-08': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2019-02-09': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2019-02-10': {'name': "Chinese New Year", 'type': 'Legal Holiday'},
        '2019-04-05': {'name': "Qingming Festival", 'type': 'Legal Holiday'},
        '2019-04-06': {'name': "Qingming Festival", 'type': 'Legal Holiday'},
        '2019-04-07': {'name': "Qingming Festival", 'type': 'Legal Holiday'},
        '2019-05-01': {'name': "Labor Day", 'type': 'Legal Holiday'},
        '2019-06-07': {'name': "Dragon Boat Festival", 'type': 'Legal Holiday'},
        '2019-06-08': {'name': "Dragon Boat Festival", 'type': 'Legal Holiday'},
        '2019-06-09': {'name': "Dragon Boat Festival", 'type': 'Legal Holiday'},
        '2019-09-13': {'name': "Mid-Autumn Festival", 'type': 'Legal Holiday'},
        '2019-09-14': {'name': "Mid-Autumn Festival", 'type': 'Legal Holiday'},
        '2019-09-15': {'name': "Mid-Autumn Festival", 'type': 'Legal Holiday'},
        '2019-10-01': {'name': "National Day", 'type': 'Legal Holiday'},
        '2019-10-02': {'name': "National Day", 'type': 'Legal Holiday'},
        '2019-10-03': {'name': "National Day", 'type': 'Legal Holiday'},
        '2019-10-04': {'name': "National Day", 'type': 'Legal Holiday'},
        '2019-10-05': {'name': "National Day", 'type': 'Legal Holiday'},
        '2019-10-06': {'name': "National Day", 'type': 'Legal Holiday'},
        '2019-10-07': {'name': "National Day", 'type': 'Legal Holiday'},
        '2019-11-11': {'name': "Singles' Day Event", 'type': 'Forum Event'},
        '2019-11-28': {'name': "Thanksgiving", 'type': 'Forum Event'},
        '2019-12-25': {'name': "Christmas", 'type': 'Forum Event'},
    }
    
    forum_events = {
        '2016-11-10': {'name': "Singles' Day Pre-Sale", 'type': 'Forum Event'},
        '2016-11-12': {'name': "Singles' Day Post", 'type': 'Forum Event'},
        '2017-06-06': {'name': "Summer Sale Event", 'type': 'Forum Event'},
        '2017-07-11': {'name': "Summer Promotion", 'type': 'Forum Event'},
        '2017-11-10': {'name': "Singles' Day Pre-Sale", 'type': 'Forum Event'},
        '2017-11-12': {'name': "Singles' Day Post", 'type': 'Forum Event'},
        '2018-06-06': {'name': "Summer Sale Event", 'type': 'Forum Event'},
        '2018-06-18': {'name': "Mid-Year Sale", 'type': 'Forum Event'},
        '2018-11-10': {'name': "Singles' Day Pre-Sale", 'type': 'Forum Event'},
        '2018-11-12': {'name': "Singles' Day Post", 'type': 'Forum Event'},
        '2019-06-06': {'name': "Summer Sale Event", 'type': 'Forum Event'},
        '2019-06-18': {'name': "Mid-Year Sale", 'type': 'Forum Event'},
        '2019-10-20': {'name': "Double 11 Pre-Sale Start", 'type': 'Forum Event'},
        '2019-11-01': {'name': "November Promotion", 'type': 'Forum Event'},
        '2019-11-10': {'name': "Singles' Day Pre-Sale", 'type': 'Forum Event'},
        '2019-11-12': {'name': "Singles' Day Post", 'type': 'Forum Event'},
        '2019-12-12': {'name': "Double 12 Event", 'type': 'Forum Event'},
    }
    
    all_events = {**holidays, **forum_events}
    
    df_holiday['is_holiday'] = False
    df_holiday['holiday_name'] = ''
    df_holiday['holiday_type'] = ''
    
    for date_str, event_info in all_events.items():
        try:
            date = pd.to_datetime(date_str)
            if date in df_holiday.index:
                df_holiday.loc[date, 'is_holiday'] = True
                df_holiday.loc[date, 'holiday_name'] = event_info['name']
                df_holiday.loc[date, 'holiday_type'] = event_info['type']
        except:
            continue
    
    df_holiday['weekday'] = df_holiday.index.dayofweek
    weekday_avg = df_holiday[~df_holiday['is_holiday']].groupby('weekday')['value'].mean()
    
    holiday_analysis = []
    
    for date_str, event_info in all_events.items():
        try:
            date = pd.to_datetime(date_str)
            if date not in df_holiday.index:
                continue
            
            holiday_value = df_holiday.loc[date, 'value']
            weekday = date.dayofweek
            weekday_baseline = weekday_avg.get(weekday, df_holiday['value'].mean())
            
            gain_coefficient = holiday_value / weekday_baseline
            gain_percent = (gain_coefficient - 1) * 100
            
            holiday_analysis.append({
                'date': date,
                'name': event_info['name'],
                'type': event_info['type'],
                'value': holiday_value,
                'baseline': weekday_baseline,
                'gain_coefficient': gain_coefficient,
                'gain_percent': gain_percent
            })
        except:
            continue
    
    analysis_df = pd.DataFrame(holiday_analysis)
    analysis_df = analysis_df.sort_values('gain_coefficient', ascending=True)
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    colors = ['#E74C3C' if x > 1 else '#3498DB' for x in analysis_df['gain_coefficient']]
    
    y_pos = np.arange(len(analysis_df))
    bars = ax.barh(y_pos, analysis_df['gain_coefficient'] - 1, 
                    left=1, color=colors, alpha=0.8, edgecolor='white', linewidth=0.5)
    
    ax.axvline(x=1, color='#2C3E50', linestyle='-', linewidth=2, label='Baseline (Normal Day)')
    
    for i, bar in enumerate(bars):
        gain = analysis_df.iloc[i]['gain_coefficient']
        gain_pct = analysis_df.iloc[i]['gain_percent']
        
        if gain > 1:
            x_pos = gain + 0.02
            align = 'left'
            label = f"+{gain_pct:.1f}%\n({int(analysis_df.iloc[i]['value']):,} views)"
        else:
            x_pos = gain - 0.02
            align = 'right'
            label = f"{gain_pct:.1f}%\n({int(analysis_df.iloc[i]['value']):,} views)"
        
        ax.text(x_pos, bar.get_y() + bar.get_height()/2, label,
               va='center', ha=align, fontsize=8, fontweight='bold')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"{row['name']}\n({row['date'].strftime('%Y-%m-%d')})" 
         for _, row in analysis_df.iterrows()],
        fontsize=7
    )
    
    ax.set_xlabel('Gain Coefficient (vs Normal Day Baseline)', fontsize=12)
    ax.set_title(
        'Holiday & Event Effect Analysis\n'
        'Page Views Gain Coefficient vs Normal Day Baseline',
        fontsize=16, fontweight='bold', pad=20
    )
    
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, facecolor='#E74C3C', alpha=0.8, label='Positive Effect (Above Baseline)'),
        plt.Rectangle((0, 0), 1, 1, facecolor='#3498DB', alpha=0.8, label='Negative Effect (Below Baseline)'),
        plt.Line2D([0], [0], color='#2C3E50', linewidth=2, label='Normal Day Baseline (1.0x)')
    ]
    
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)
    
    ax.grid(True, alpha=0.3, axis='x')
    
    stats_text = f"Total Events Analyzed: {len(analysis_df)}\n"
    stats_text += f"Positive Effects: {len(analysis_df[analysis_df['gain_coefficient'] > 1])}\n"
    stats_text += f"Negative Effects: {len(analysis_df[analysis_df['gain_coefficient'] <= 1])}\n"
    stats_text += f"Average Gain: {(analysis_df['gain_coefficient'].mean() - 1) * 100:.1f}%\n"
    stats_text += f"Max Gain: {(analysis_df['gain_coefficient'].max() - 1) * 100:.1f}%"
    
    fig.text(0.02, 0.02, stats_text, fontsize=10,
            bbox=dict(facecolor='white', alpha=0.9, edgecolor='lightgray', pad=5))
    
    plt.tight_layout()
    fig.savefig('holiday_effect_plot.png', dpi=150, bbox_inches='tight')
    return fig
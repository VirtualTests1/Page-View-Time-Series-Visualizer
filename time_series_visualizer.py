"""
Time Series Visualizer for Page View Data
==========================================

This module provides advanced visualization functions for analyzing time series data
of page views from the freeCodeCamp forum (2016-2019).

Visualization Functions:
- draw_line_plot: Basic time series line plot
- draw_bar_plot: Monthly average bar plot grouped by year
- draw_box_plot: Year-wise and month-wise box plots
- draw_radial_ripple_plot: Polar coordinate visualization with seasonal coloring
- draw_calendar_mosaic_plot: Calendar-based heatmap with dynamic sizing
- draw_peak_valley_chord_plot: Circular chord diagram for month-to-month flows
- draw_stl_decomposition_plot: STL time series decomposition (trend, seasonal, residual)
- draw_holiday_effect_plot: Holiday and event impact analysis with gain coefficients

Dependencies:
- matplotlib: For plotting
- pandas: For data manipulation
- seaborn: For statistical visualizations
- numpy: For numerical operations
- statsmodels (optional): For STL decomposition
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pandas.plotting import register_matplotlib_converters
register_matplotlib_converters()
import numpy as np
from datetime import datetime, timedelta
from matplotlib.colors import ListedColormap
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import os
import warnings
warnings.filterwarnings('ignore')

STL_AVAILABLE = False
try:
    from statsmodels.tsa.seasonal import STL, seasonal_decompose
    STL_AVAILABLE = True
except ImportError:
    STL_AVAILABLE = False

df = pd.read_csv('fcc-forum-pageviews.csv', parse_dates=['date'], index_col='date')

print(df.head())

df = df[(df['value'] >= df['value'].quantile(0.025)) & (df['value'] <= df['value'].quantile(0.975))]


def _save_figure(fig, filename, dpi=150, **kwargs):
    """
    Helper function to safely save a matplotlib figure with path validation.
    
    Args:
        fig: matplotlib Figure object to save
        filename (str): Output filename (should include .png extension)
        dpi (int): Resolution for output image (default: 150)
        **kwargs: Additional keyword arguments passed to fig.savefig()
    
    Returns:
        bool: True if save was successful, False otherwise
    
    Note:
        - Creates directory if it doesn't exist
        - Adds timestamp to filename if file already exists to avoid overwriting
        - Handles all save-related exceptions gracefully
    """
    try:
        if os.path.dirname(filename):
            os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        if os.path.exists(filename):
            base, ext = os.path.splitext(filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{base}_{timestamp}{ext}"
        
        fig.savefig(filename, dpi=dpi, bbox_inches='tight', **kwargs)
        return True
    except Exception as e:
        print(f"Warning: Could not save figure to {filename}. Error: {e}")
        return False


def _get_chinese_holidays(year):
    """
    Generate Chinese legal holidays for a given year based on observed patterns.
    
    Args:
        year (int): The year for which to generate holidays
    
    Returns:
        dict: Dictionary with date strings as keys and holiday info as values
              Format: {'YYYY-MM-DD': {'name': 'Holiday Name', 'type': 'Legal Holiday'}}
    
    Note:
        This function uses approximate lunar calendar calculations and may not be
        100% accurate for all years. For production use, consider using a dedicated
        holiday library like `chinese-calendar` or `holidays`.
    """
    holidays = {}
    
    new_year = f"{year}-01-01"
    holidays[new_year] = {'name': "New Year's Day", 'type': 'Legal Holiday'}
    
    lunar_new_year_approx = {
        2016: '02-08', 2017: '01-28', 2018: '02-16', 2019: '02-05',
        2020: '01-25', 2021: '02-12', 2022: '02-01', 2023: '01-22', 2024: '02-10',
        2025: '01-29'
    }
    
    cny_date = lunar_new_year_approx.get(year, '02-01')
    cny_dt = datetime(year, int(cny_date.split('-')[0]), int(cny_date.split('-')[1]))
    
    for i in range(-1, 7):
        holiday_dt = cny_dt + timedelta(days=i)
        date_str = holiday_dt.strftime('%Y-%m-%d')
        if i == -1:
            holidays[date_str] = {'name': "Chinese New Year Eve", 'type': 'Legal Holiday'}
        else:
            holidays[date_str] = {'name': "Chinese New Year", 'type': 'Legal Holiday'}
    
    qingming_approx = {
        2016: '04-04', 2017: '04-04', 2018: '04-05', 2019: '04-05',
        2020: '04-04', 2021: '04-04', 2022: '04-05', 2023: '04-05', 2024: '04-04',
        2025: '04-04'
    }
    qm_date = qingming_approx.get(year, '04-05')
    for i in range(3):
        dt = datetime(year, 4, 4 + i if int(qm_date.split('-')[1]) == 4 else 5 + i - 1)
        date_str = dt.strftime('%Y-%m-%d')
        holidays[date_str] = {'name': "Qingming Festival", 'type': 'Legal Holiday'}
    
    labor_day = f"{year}-05-01"
    holidays[labor_day] = {'name': "Labor Day", 'type': 'Legal Holiday'}
    
    dragon_boat_approx = {
        2016: '06-09', 2017: '05-30', 2018: '06-18', 2019: '06-07',
        2020: '06-25', 2021: '06-14', 2022: '06-03', 2023: '06-22', 2024: '06-10',
        2025: '05-31'
    }
    db_date = dragon_boat_approx.get(year, '06-10')
    db_month, db_day = map(int, db_date.split('-'))
    for i in range(3):
        dt = datetime(year, db_month, db_day + i - 1)
        date_str = dt.strftime('%Y-%m-%d')
        holidays[date_str] = {'name': "Dragon Boat Festival", 'type': 'Legal Holiday'}
    
    mid_autumn_approx = {
        2016: '09-15', 2017: '10-04', 2018: '09-24', 2019: '09-13',
        2020: '10-01', 2021: '09-21', 2022: '09-10', 2023: '09-29', 2024: '09-17',
        2025: '10-06'
    }
    ma_date = mid_autumn_approx.get(year, '09-15')
    ma_month, ma_day = map(int, ma_date.split('-'))
    for i in range(3):
        dt = datetime(year, ma_month, ma_day + i - 1)
        date_str = dt.strftime('%Y-%m-%d')
        if year == 2017 and ma_month == 10:
            holidays[date_str] = {'name': "National Day/Mid-Autumn", 'type': 'Legal Holiday'}
        else:
            holidays[date_str] = {'name': "Mid-Autumn Festival", 'type': 'Legal Holiday'}
    
    for i in range(7):
        dt = datetime(year, 10, 1 + i)
        date_str = dt.strftime('%Y-%m-%d')
        if date_str not in holidays:
            holidays[date_str] = {'name': "National Day", 'type': 'Legal Holiday'}
    
    if year >= 2000:
        oct_8 = f"{year}-10-08"
        if oct_8 not in holidays:
            holidays[oct_8] = {'name': "National Day", 'type': 'Legal Holiday'}
    
    return holidays


def _get_forum_events(year):
    """
    Generate forum/marketing events for a given year.
    
    Args:
        year (int): The year for which to generate events
    
    Returns:
        dict: Dictionary with date strings as keys and event info as values
              Format: {'YYYY-MM-DD': {'name': 'Event Name', 'type': 'Forum Event'}}
    
    Note:
        These are typical e-commerce and forum events observed in the data.
        Adjust dates based on actual business calendar if needed.
    """
    events = {}
    
    singles_day = f"{year}-11-11"
    events[singles_day] = {'name': "Singles' Day Event", 'type': 'Forum Event'}
    
    singles_pre = f"{year}-11-10"
    events[singles_pre] = {'name': "Singles' Day Pre-Sale", 'type': 'Forum Event'}
    
    singles_post = f"{year}-11-12"
    events[singles_post] = {'name': "Singles' Day Post", 'type': 'Forum Event'}
    
    double_12 = f"{year}-12-12"
    events[double_12] = {'name': "Double 12 Event", 'type': 'Forum Event'}
    
    mid_year_sale = f"{year}-06-18"
    events[mid_year_sale] = {'name': "Mid-Year Sale", 'type': 'Forum Event'}
    
    summer_sale = f"{year}-06-06"
    events[summer_sale] = {'name': "Summer Sale Event", 'type': 'Forum Event'}
    
    nov_promo = f"{year}-11-01"
    events[nov_promo] = {'name': "November Promotion", 'type': 'Forum Event'}
    
    if year >= 2019:
        presale_start = f"{year}-10-20"
        events[presale_start] = {'name': "Double 11 Pre-Sale Start", 'type': 'Forum Event'}
    
    summer_promo = f"{year}-07-11"
    events[summer_promo] = {'name': "Summer Promotion", 'type': 'Forum Event'}
    
    thanksgiving_dates = {
        2016: '11-24', 2017: '11-23', 2018: '11-22', 2019: '11-28',
        2020: '11-26', 2021: '11-25', 2022: '11-24', 2023: '11-23', 2024: '11-28',
        2025: '11-27'
    }
    tg_date = thanksgiving_dates.get(year, '11-28')
    thanksgiving = f"{year}-{tg_date}"
    events[thanksgiving] = {'name': "Thanksgiving", 'type': 'Forum Event'}
    
    christmas = f"{year}-12-25"
    events[christmas] = {'name': "Christmas", 'type': 'Forum Event'}
    
    return events


def draw_line_plot():
    """
    Create a line plot showing daily page views over time.
    
    This is the basic time series visualization that plots the raw page view
    values against their dates. It helps visualize overall trends and major
    fluctuations in the data.
    
    Returns:
        matplotlib.figure.Figure: The generated figure object
    
    Visual Elements:
        - Red line representing daily page views
        - X-axis: Date range from May 2016 to December 2019
        - Y-axis: Page view counts
        - Title: "Daily freeCodeCamp Forum Page Views 5/2016-12/2019"
    
    Output File:
        line_plot.png
    
    Example:
        >>> fig = draw_line_plot()
        >>> plt.show()
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(df.index, df['value'], color='red', linewidth=1)
    
    ax.set_title('Daily freeCodeCamp Forum Page Views 5/2016-12/2019')
    ax.set_xlabel('Date')
    ax.set_ylabel('Page Views')
    
    _save_figure(fig, 'line_plot.png')
    return fig


def draw_bar_plot():
    """
    Create a bar plot showing average daily page views per month, grouped by year.
    
    This visualization aggregates the daily data into monthly averages and displays
    them as grouped bars, making it easy to compare month-to-month patterns across
    different years.
    
    Returns:
        matplotlib.figure.Figure: The generated figure object
    
    Visual Elements:
        - Grouped bars with each month represented by a different color
        - X-axis: Years (2016, 2017, 2018, 2019)
        - Y-axis: Average page views per day
        - Legend: Months from January to December
    
    Output File:
        bar_plot.png
    
    Example:
        >>> fig = draw_bar_plot()
        >>> plt.show()
    """
    df_bar = df.copy()
    
    df_bar['year'] = df_bar.index.year
    df_bar['month'] = df_bar.index.month_name()
    
    df_bar['month'] = pd.Categorical(df_bar['month'], 
        categories=['January', 'February', 'March', 'April', 'May', 'June', 
                   'July', 'August', 'September', 'October', 'November', 'December'], 
        ordered=True)

    df_pivot = df_bar.groupby(['year', 'month'])['value'].mean().unstack()

    fig = df_pivot.plot(kind='bar', figsize=(12, 6)).figure
    
    plt.title('Average Daily Page Views per Month')
    plt.xlabel('Years')
    plt.ylabel('Average Page Views')

    _save_figure(fig, 'bar_plot.png')
    return fig


def draw_box_plot():
    """
    Create two box plots showing year-wise and month-wise distributions of page views.
    
    Box plots are excellent for visualizing the distribution of data, including
    median values, quartiles, and outliers. This function creates two side-by-side
    box plots: one showing trends across years, and another showing seasonal
    patterns across months.
    
    Returns:
        matplotlib.figure.Figure: The generated figure object
    
    Visual Elements:
        - Left plot: Year-wise box plot (shows trend over time)
        - Right plot: Month-wise box plot (shows seasonality)
        - Each box shows median, Q1, Q3, and outliers
        - Uses seaborn's boxplot function for enhanced aesthetics
    
    Output File:
        box_plot.png
    
    Example:
        >>> fig = draw_box_plot()
        >>> plt.show()
    """
    df_box = df.copy()
    df_box.reset_index(inplace=True)
    df_box['year'] = [d.year for d in df_box.date]
    df_box['month'] = [d.strftime('%b') for d in df_box.date]
    
    df_box['value'] = df_box['value'].astype(np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    sns.boxplot(x="year", y="value", data=df_box, ax=axes[0])
    axes[0].set_title('Year-wise Box Plot (Trend)')
    axes[0].set_xlabel('Year')
    axes[0].set_ylabel('Page Views')
    
    sns.boxplot(x="month", y="value", data=df_box, ax=axes[1], 
                order=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    axes[1].set_title('Month-wise Box Plot (Seasonality)')
    axes[1].set_xlabel('Month')
    axes[1].set_ylabel('Page Views')

    _save_figure(fig, 'box_plot.png')
    return fig


def draw_radial_ripple_plot(figsize=(14, 14), cmap_season=None, alpha=0.7, base_size=20):
    """
    Create a radial (polar) ripple plot showing page views with seasonal coloring.
    
    This visualization uses polar coordinates where:
    - Angular position (theta): Day of year (Jan=0 degrees, Dec=330 degrees)
    - Radial position (r): Year + normalized page view value
        - Inner rings: Earlier years
        - Outer rings: Later years
        - Distance from year baseline: Page view magnitude
    - Color: Season (Spring, Summer, Autumn, Winter)
    - Point size: Normalized page view value
    
    Args:
        figsize (tuple): Figure dimensions in inches (default: (14, 14))
        cmap_season (dict): Custom color mapping for seasons. If None, uses default:
            - Spring: Green (#4CAF50)
            - Summer: Orange (#FF9800)
            - Autumn: Brown (#795548)
            - Winter: Blue (#2196F3)
        alpha (float): Transparency of data points (0.0 to 1.0, default: 0.7)
        base_size (int): Minimum point size in pixels (default: 20)
    
    Returns:
        matplotlib.figure.Figure: The generated figure object, or None if error occurs
    
    Visual Elements:
        - Polar coordinate system with North at top (January)
        - Clockwise direction from January to December
        - Radial ticks labeled by year
        - Angular ticks labeled by month
        - Legend explaining seasonal colors
        - Points sized by page view magnitude
    
    Output File:
        radial_ripple_plot.png
    
    Example:
        >>> # Default parameters
        >>> fig = draw_radial_ripple_plot()
        >>> 
        >>> # Custom colors and sizing
        >>> custom_colors = {'Spring': '#90EE90', 'Summer': '#FFA500', 
        ...                  'Autumn': '#CD853F', 'Winter': '#87CEEB'}
        >>> fig = draw_radial_ripple_plot(figsize=(16, 16), cmap_season=custom_colors,
        ...                                 alpha=0.8, base_size=30)
    """
    try:
        df_radial = df.copy()
        df_radial['day_of_year'] = df_radial.index.dayofyear
        df_radial['year'] = df_radial.index.year
        df_radial['month'] = df_radial.index.month
        
        def get_season(month):
            """Map month number to season name."""
            if month in [3, 4, 5]:
                return 'Spring'
            elif month in [6, 7, 8]:
                return 'Summer'
            elif month in [9, 10, 11]:
                return 'Autumn'
            else:
                return 'Winter'
        
        df_radial['season'] = df_radial['month'].apply(get_season)
        
        if cmap_season is None:
            season_colors = {
                'Spring': '#4CAF50',
                'Summer': '#FF9800',
                'Autumn': '#795548',
                'Winter': '#2196F3'
            }
        else:
            season_colors = cmap_season
        
        fig, ax = plt.subplots(figsize=figsize, subplot_kw={'projection': 'polar'})
        
        unique_years = sorted(df_radial['year'].unique())
        n_years = len(unique_years)
        
        if n_years == 0:
            print("Error: No year data available for radial plot")
            return None
        
        year_normalizer = {year: i / max(n_years, 1) for i, year in enumerate(unique_years)}
        
        value_min = df_radial['value'].min()
        value_max = df_radial['value'].max()
        
        if value_max == value_min:
            value_max = value_min + 1
        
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
                    c=season_colors.get(season, '#888888'),
                    alpha=alpha,
                    s=base_size + (value_scaled * 50),
                    edgecolors='white',
                    linewidth=0.5,
                    zorder=5
                )
        
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(1)
        
        month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        month_angles = np.linspace(0, 2*np.pi, 12, endpoint=False)
        ax.set_xticks(month_angles)
        ax.set_xticklabels(month_labels, fontsize=12, fontweight='bold')
        
        yticks = [year_normalizer[year] + 0.1 for year in unique_years]
        ax.set_yticks(yticks)
        ax.set_yticklabels(unique_years, fontsize=10)
        ax.set_rlim(0, 1.2)
        
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', 
                      markerfacecolor=season_colors.get('Spring', '#888888'),
                      markersize=10, label='Spring (Mar-May)'),
            plt.Line2D([0], [0], marker='o', color='w', 
                      markerfacecolor=season_colors.get('Summer', '#888888'),
                      markersize=10, label='Summer (Jun-Aug)'),
            plt.Line2D([0], [0], marker='o', color='w', 
                      markerfacecolor=season_colors.get('Autumn', '#888888'),
                      markersize=10, label='Autumn (Sep-Nov)'),
            plt.Line2D([0], [0], marker='o', color='w', 
                      markerfacecolor=season_colors.get('Winter', '#888888'),
                      markersize=10, label='Winter (Dec-Feb)')
        ]
        
        ax.legend(handles=legend_elements, loc='upper right',
                 bbox_to_anchor=(1.3, 1.1), fontsize=12, title='Seasons')
        
        ax.set_title(
            'Page Views Radial Ripple Plot\n'
            'Center: Early Year, Outer: Late Year\n'
            'Radius: Page View Volume, Color: Season',
            fontsize=14, pad=20, fontweight='bold'
        )
        
        plt.tight_layout()
        _save_figure(fig, 'radial_ripple_plot.png')
        return fig
        
    except Exception as e:
        print(f"Error in draw_radial_ripple_plot: {e}")
        import traceback
        traceback.print_exc()
        return None


def draw_calendar_mosaic_plot(figsize=None, cmap='YlOrRd', 
                               label_threshold_quantile=0.8,
                               min_size=0.2, max_size=0.8):
    """
    Create a calendar-based mosaic plot where each day is represented by a colored block.
    
    This visualization arranges data in a calendar grid format where:
    - Each row represents a day of the week (Monday to Sunday)
    - Each column represents a week of the year
    - Block color intensity: Page view magnitude (darker = higher)
    - Block size: Page view magnitude (larger = higher)
    - Text labels: High-volume days show actual page view counts
    
    Args:
        figsize (tuple): Figure dimensions. If None, automatically sized based
                        on number of years: (18, 5 * n_years)
        cmap (str): Colormap name for intensity encoding (default: 'YlOrRd')
                   Other good options: 'viridis', 'plasma', 'Blues', 'Greens'
        label_threshold_quantile (float): Quantile threshold for labeling high-volume
                                          days. Days above this quantile get numeric
                                          labels. Range: 0.0 to 1.0 (default: 0.8)
        min_size (float): Minimum block size as fraction of cell (default: 0.2)
                         Range: 0.0 to 1.0
        max_size (float): Maximum block size as fraction of cell (default: 0.8)
                         Range: 0.0 to 1.0, must be > min_size
    
    Returns:
        matplotlib.figure.Figure: The generated figure object, or None if error occurs
    
    Visual Elements:
        - One subplot per year in the dataset
        - Calendar grid with week numbers on x-axis
        - Day names (Mon-Sun) on y-axis
        - Month labels at appropriate week positions
        - Color bar showing page view value mapping
        - Highlighted labels for top quantile days
    
    Output File:
        calendar_mosaic_plot.png
    
    Example:
        >>> # Default parameters
        >>> fig = draw_calendar_mosaic_plot()
        >>> 
        >>> # Custom configuration: Viridis colormap, label top 10% days
        >>> fig = draw_calendar_mosaic_plot(cmap='viridis', 
        ...                                 label_threshold_quantile=0.9,
        ...                                 min_size=0.3, max_size=0.9)
    """
    try:
        df_cal = df.copy()
        df_cal['year'] = df_cal.index.year
        df_cal['month'] = df_cal.index.month
        df_cal['day'] = df_cal.index.day
        df_cal['weekday'] = df_cal.index.dayofweek
        
        unique_years = sorted(df_cal['year'].unique())
        n_years = len(unique_years)
        
        if n_years == 0:
            print("Error: No year data available for calendar plot")
            return None
        
        if figsize is None:
            figsize = (18, 5 * n_years)
        
        fig, axes = plt.subplots(n_years, 1, figsize=figsize)
        if n_years == 1:
            axes = [axes]
        
        value_min = df_cal['value'].min()
        value_max = df_cal['value'].max()
        
        if value_max == value_min:
            value_max = value_min + 1
        
        value_threshold = df_cal['value'].quantile(label_threshold_quantile)
        
        def normalize_value(val):
            """Normalize value to [0, 1] range."""
            return (val - value_min) / (value_max - value_min)
        
        for idx, year in enumerate(unique_years):
            ax = axes[idx]
            year_data = df_cal[df_cal['year'] == year].copy()
            
            if len(year_data) == 0:
                continue
            
            year_start = pd.Timestamp(year=year, month=1, day=1)
            year_start_weekday = year_start.dayofweek
            
            for _, row in year_data.iterrows():
                date = row.name
                day_of_year = date.dayofyear
                week = ((day_of_year + year_start_weekday - 1) // 7)
                weekday = date.dayofweek
                
                norm_val = normalize_value(row['value'])
                
                size_factor = min_size + (norm_val * (max_size - min_size))
                
                color = plt.cm.get_cmap(cmap)(norm_val)
                
                rect = Rectangle(
                    (week - size_factor/2, weekday - size_factor/2),
                    size_factor, size_factor,
                    facecolor=color,
                    edgecolor='white',
                    linewidth=0.5,
                    alpha=0.9
                )
                ax.add_patch(rect)
                
                if row['value'] >= value_threshold:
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
            
            ax.set_title(
                f'Calendar Mosaic - {year}\n'
                'Block Size & Color: Page View Volume',
                fontsize=14, fontweight='bold', pad=15
            )
            
            ax.grid(True, alpha=0.3, linestyle='-', color='lightgray')
            ax.set_aspect('equal')
        
        sm = plt.cm.ScalarMappable(cmap=cmap, 
                                   norm=plt.Normalize(vmin=value_min, vmax=value_max))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes, orientation='vertical', 
                           fraction=0.02, pad=0.02)
        cbar.set_label('Page Views', fontsize=12)
        cbar.ax.tick_params(labelsize=10)
        
        plt.tight_layout()
        _save_figure(fig, 'calendar_mosaic_plot.png')
        return fig
        
    except Exception as e:
        print(f"Error in draw_calendar_mosaic_plot: {e}")
        import traceback
        traceback.print_exc()
        return None


def draw_peak_valley_chord_plot(figsize=(14, 14), cmap='viridis',
                                  remove_outliers=True, outlier_quantile=0.95,
                                  max_arrow_width=8.0, min_arrow_width=0.5):
    """
    Create a circular chord diagram showing month-to-month page view flows.
    
    This visualization uses a circular layout where:
    - Nodes (circles): Represent months (Jan-Dec arranged in a circle)
    - Node size: Average page view volume for that month
    - Node color: Relative page view value (viridis colormap)
    - Arcs (arrows): Show month-to-month changes
        - Color: Orange for increases, Teal for decreases
        - Width: Magnitude of percentage change
        - Style: Solid for increases, dashed for decreases
    
    Args:
        figsize (tuple): Figure dimensions in inches (default: (14, 14))
        cmap (str): Colormap for node coloring (default: 'viridis')
        remove_outliers (bool): Whether to remove extreme values before
                               calculating changes (default: True)
        outlier_quantile (float): Quantile threshold for outlier removal.
                                 Values above this quantile are capped.
                                 Range: 0.5 to 1.0 (default: 0.95)
        max_arrow_width (float): Maximum arrow line width (default: 8.0)
        min_arrow_width (float): Minimum arrow line width (default: 0.5)
    
    Returns:
        matplotlib.figure.Figure: The generated figure object, or None if error occurs
    
    Visual Elements:
        - Circular arrangement of 12 month nodes
        - Node labels with month name and average page views
        - Curved arrows showing month-to-month transitions
        - Legend explaining arrow colors and styles
        - Title explaining all visual encodings
    
    Output File:
        peak_valley_chord_plot.png
    
    Example:
        >>> # Default parameters
        >>> fig = draw_peak_valley_chord_plot()
        >>> 
        >>> # More conservative outlier handling, thicker arrows
        >>> fig = draw_peak_valley_chord_plot(cmap='plasma',
        ...                                     outlier_quantile=0.99,
        ...                                     max_arrow_width=10.0)
    """
    try:
        df_chord = df.copy()
        df_chord['year'] = df_chord.index.year
        df_chord['month'] = df_chord.index.month
        
        monthly_avg = df_chord.groupby(['year', 'month'])['value'].mean().reset_index()
        monthly_avg = monthly_avg.sort_values(['year', 'month'])
        
        if len(monthly_avg) < 2:
            print("Error: Not enough monthly data for chord plot")
            return None
        
        monthly_avg['prev_value'] = monthly_avg['value'].shift(1)
        monthly_avg['change'] = monthly_avg['value'] - monthly_avg['prev_value']
        
        valid_mask = monthly_avg['prev_value'] > 0
        monthly_avg.loc[valid_mask, 'change_pct'] = (
            monthly_avg.loc[valid_mask, 'change'] / 
            monthly_avg.loc[valid_mask, 'prev_value'].abs()
        )
        monthly_avg.loc[~valid_mask, 'change_pct'] = 0
        
        if remove_outliers and 'change_pct' in monthly_avg.columns:
            valid_changes = monthly_avg['change_pct'].dropna()
            if len(valid_changes) > 0:
                upper_bound = valid_changes.quantile(outlier_quantile)
                lower_bound = valid_changes.quantile(1 - outlier_quantile)
                monthly_avg['change_pct'] = monthly_avg['change_pct'].clip(
                    lower=lower_bound, upper=upper_bound
                )
        
        monthly_avg = monthly_avg.dropna(subset=['change_pct'])
        
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        n_months = 12
        
        fig, ax = plt.subplots(figsize=figsize)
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
        
        if max_monthly == min_monthly:
            max_monthly = min_monthly + 1
        
        for month in range(1, 13):
            x, y = node_positions[month]
            
            if month in monthly_stats.index:
                norm_val = (monthly_stats[month] - min_monthly) / (max_monthly - min_monthly)
            else:
                norm_val = 0.5
            
            node_size = 300 + (norm_val * 1500)
            
            color = plt.cm.get_cmap(cmap)(norm_val)
            
            ax.scatter(x, y, s=node_size, color=color, alpha=0.8,
                      edgecolors='darkgray', linewidth=2, zorder=10)
            
            label_x = 1.15 * np.cos(angles[month-1])
            label_y = 1.15 * np.sin(angles[month-1])
            
            ax.text(label_x, label_y, month_names[month-1],
                   ha='center', va='center', fontsize=12, fontweight='bold',
                   bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=2))
            
            if month in monthly_stats.index:
                avg_views = int(monthly_stats[month])
                ax.text(x, y - 0.08, f"{avg_views:,}",
                       ha='center', va='top', fontsize=9, color='darkslateblue', 
                       fontweight='bold')
        
        max_abs_change = monthly_avg['change_pct'].abs().max()
        if max_abs_change == 0:
            max_abs_change = 1
        
        for _, row in monthly_avg.iterrows():
            from_month = int(row['month']) if row['month'] > 1 else 12
            to_month = int(row['month'])
            
            x1, y1 = node_positions[from_month]
            x2, y2 = node_positions[to_month]
            
            if from_month == to_month:
                continue
            
            change_pct = row['change_pct']
            if pd.isna(change_pct):
                continue
            
            abs_change = min(abs(change_pct), max_abs_change)
            
            line_width = min_arrow_width + (abs_change / max_abs_change) * (max_arrow_width - min_arrow_width)
            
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
                zorder=1,
                linestyle=linestyle
            )
            ax.add_patch(arrow)
        
        legend_elements = [
            plt.Line2D([0], [0], color='#FF5722', linewidth=3, 
                      label='Increase from Previous Month'),
            plt.Line2D([0], [0], color='#009688', linewidth=3, linestyle='--',
                      label='Decrease from Previous Month')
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
        _save_figure(fig, 'peak_valley_chord_plot.png')
        return fig
        
    except Exception as e:
        print(f"Error in draw_peak_valley_chord_plot: {e}")
        import traceback
        traceback.print_exc()
        return None


def draw_stl_decomposition_plot(figsize=(16, 14), robust=True,
                                  fallback_period=7, use_seasonal_decompose_fallback=True):
    """
    Perform STL (Seasonal and Trend decomposition using Loess) decomposition
    and visualize the components.
    
    STL decomposition breaks down a time series into three components:
    1. Trend: Long-term movement (e.g., overall growth/decline)
    2. Seasonal: Periodic fluctuations (e.g., weekly, monthly, yearly patterns)
    3. Residual: Remaining noise/irregular component
    
    This function automatically detects appropriate periods based on data length
    and handles missing statsmodels dependency gracefully.
    
    Args:
        figsize (tuple): Figure dimensions (default: (16, 14))
        robust (bool): Whether to use robust fitting that is less sensitive
                      to outliers (default: True)
        fallback_period (int): Period to use for seasonal_decompose fallback
                              when statsmodels STL is unavailable. Common values:
                              - 7 for weekly pattern
                              - 12 for monthly pattern
                              - 365 for yearly pattern (default: 7)
        use_seasonal_decompose_fallback (bool): Whether to use the simpler
                                                seasonal_decompose as fallback
                                                when STL is unavailable
                                                (default: True)
    
    Returns:
        matplotlib.figure.Figure: The generated figure object, or None if error occurs
    
    Visual Elements:
        - 4 vertically stacked subplots with shared x-axis
        - Top: Observed (original) time series
        - Second: Trend component (red line with fill)
        - Third: Seasonal component (blue line with fill)
        - Bottom: Residual component (green bars for positive, orange for negative)
        - Statistics box showing data range, count, and decomposition period
        - Legend explaining component colors
    
    Output File:
        stl_decomposition_plot.png
    
    Notes:
        - Requires statsmodels library for full STL functionality
        - If statsmodels is not installed, falls back to simpler methods
        - Auto-detects period: tries 365 days (annual), then 7 days (weekly)
    
    Example:
        >>> # Default parameters
        >>> fig = draw_stl_decomposition_plot()
        >>> 
        >>> # Custom configuration for monthly data
        >>> fig = draw_stl_decomposition_plot(figsize=(14, 12),
        ...                                     fallback_period=12)
    """
    try:
        df_stl = df.copy()
        
        daily_data = df_stl['value'].resample('D').mean()
        daily_data = daily_data.interpolate()
        
        n_points = len(daily_data)
        result = None
        period_used = fallback_period
        
        if STL_AVAILABLE:
            if n_points >= 2 * 365:
                period_used = 365
            elif n_points >= 2 * 30:
                period_used = 30
            else:
                period_used = min(fallback_period, n_points // 2)
            
            if period_used < 2:
                period_used = 2
            
            try:
                stl = STL(daily_data, period=period_used, robust=robust)
                result = stl.fit()
                print(f"STL decomposition successful with period={period_used}")
            except Exception as e:
                print(f"STL failed with period={period_used}: {e}")
                if use_seasonal_decompose_fallback:
                    try:
                        period_used = min(fallback_period, n_points // 2)
                        if period_used < 2:
                            period_used = 2
                        result = seasonal_decompose(daily_data, period=period_used, 
                                                    extrapolate_trend='freq')
                        print(f"Fallback to seasonal_decompose with period={period_used}")
                    except Exception as e2:
                        print(f"seasonal_decompose also failed: {e2}")
        else:
            print("Warning: statsmodels not available. STL decomposition disabled.")
            if use_seasonal_decompose_fallback:
                print("Attempting simple moving average decomposition...")
                try:
                    period_used = min(fallback_period, n_points // 2)
                    if period_used < 2:
                        period_used = 2
                    
                    trend = daily_data.rolling(window=period_used, center=True).mean()
                    trend = trend.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
                    
                    detrended = daily_data - trend
                    seasonal = detrended.groupby(detrended.index.dayofweek).transform('mean')
                    
                    residual = daily_data - trend - seasonal
                    
                    class SimpleResult:
                        def __init__(self):
                            self.observed = daily_data
                            self.trend = trend
                            self.seasonal = seasonal
                            self.resid = residual
                    
                    result = SimpleResult()
                    print(f"Simple decomposition created with period={period_used}")
                except Exception as e2:
                    print(f"Simple decomposition also failed: {e2}")
        
        if result is None:
            print("Error: Could not perform any decomposition")
            return None
        
        fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)
        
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
        residual_colors = ['#27AE60' if x >= 0 else '#E67E22' for x in residual.values]
        ax4.bar(residual.index, residual.values, color=residual_colors, width=1.0, alpha=0.7)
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
        stats_text += f"Decomposition Period: {period_used} days"
        if not STL_AVAILABLE:
            stats_text += "\n(Using simple decomposition - statsmodels not available)"
        
        fig.text(0.02, 0.02, stats_text, fontsize=10,
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='lightgray', pad=5))
        
        plt.tight_layout()
        _save_figure(fig, 'stl_decomposition_plot.png')
        return fig
        
    except Exception as e:
        print(f"Error in draw_stl_decomposition_plot: {e}")
        import traceback
        traceback.print_exc()
        return None


def draw_holiday_effect_plot(figsize=(16, 10), use_dynamic_holidays=True,
                              custom_holidays=None, custom_events=None,
                              baseline_method='weekday', sort_by='gain'):
    """
    Analyze and visualize the impact of holidays and special events on page views.
    
    This function calculates "gain coefficients" by comparing page views on
    holiday/event days to appropriate baseline values. Gain coefficient > 1.0
    means the day had higher than expected traffic; < 1.0 means lower.
    
    Args:
        figsize (tuple): Figure dimensions (default: (16, 10))
        use_dynamic_holidays (bool): Whether to dynamically generate holiday dates
                                     based on data year range, rather than using
                                     hardcoded dates (default: True)
        custom_holidays (dict): Optional custom holidays to add/override.
                               Format: {'YYYY-MM-DD': {'name': 'Holiday Name', 
                                                      'type': 'Legal Holiday'}}
        custom_events (dict): Optional custom events to add/override.
                             Format: {'YYYY-MM-DD': {'name': 'Event Name',
                                                      'type': 'Forum Event'}}
        baseline_method (str): Method to calculate baseline for comparison:
                              - 'weekday': Compare to same weekday average (default)
                              - 'overall': Compare to overall average
        sort_by (str): How to sort the bars:
                      - 'gain': By gain coefficient (default)
                      - 'date': By calendar date
                      - 'value': By absolute page view value
    
    Returns:
        matplotlib.figure.Figure: The generated figure object, or None if error occurs
    
    Visual Elements:
        - Horizontal bar chart showing gain coefficients
        - Baseline at x=1.0 (dark vertical line)
        - Red bars: Positive effect (gain > 1.0, traffic higher than expected)
        - Blue bars: Negative effect (gain <= 1.0, traffic lower than expected)
        - Value labels on each bar showing % gain and actual page views
        - Statistics box with summary metrics
        - Y-axis labels showing event name and date
    
    Holiday/Event Types:
        - Legal Holidays: Chinese national holidays (Spring Festival, National Day, etc.)
        - Forum Events: Marketing and e-commerce events (Singles' Day, 618 Sale, etc.)
    
    Output File:
        holiday_effect_plot.png
    
    Example:
        >>> # Default parameters
        >>> fig = draw_holiday_effect_plot()
        >>> 
        >>> # Add custom events and sort by date
        >>> my_events = {
        ...     '2019-07-15': {'name': 'Summer Sale', 'type': 'Forum Event'},
        ...     '2019-08-20': {'name': 'Anniversary', 'type': 'Forum Event'}
        ... }
        >>> fig = draw_holiday_effect_plot(custom_events=my_events,
        ...                                 sort_by='date')
    """
    try:
        df_holiday = df.copy()
        
        min_year = df_holiday.index.year.min()
        max_year = df_holiday.index.year.max()
        
        all_events = {}
        
        if use_dynamic_holidays:
            for year in range(min_year, max_year + 1):
                year_holidays = _get_chinese_holidays(year)
                all_events.update(year_holidays)
                
                year_events = _get_forum_events(year)
                all_events.update(year_events)
        
        if custom_holidays:
            all_events.update(custom_holidays)
        
        if custom_events:
            all_events.update(custom_events)
        
        if not all_events:
            print("Warning: No holiday/event dates available for analysis")
            return None
        
        df_holiday['is_holiday'] = False
        df_holiday['holiday_name'] = ''
        df_holiday['holiday_type'] = ''
        
        for date_str, event_info in all_events.items():
            try:
                date = pd.to_datetime(date_str)
                if date in df_holiday.index:
                    df_holiday.loc[date, 'is_holiday'] = True
                    df_holiday.loc[date, 'holiday_name'] = event_info.get('name', 'Unknown')
                    df_holiday.loc[date, 'holiday_type'] = event_info.get('type', 'Event')
            except Exception as e:
                print(f"Warning: Could not process date {date_str}: {e}")
                continue
        
        df_holiday['weekday'] = df_holiday.index.dayofweek
        
        non_holiday = df_holiday[~df_holiday['is_holiday']]
        
        if baseline_method == 'weekday':
            weekday_avg = non_holiday.groupby('weekday')['value'].mean()
            overall_avg = non_holiday['value'].mean()
        else:
            overall_avg = non_holiday['value'].mean()
            weekday_avg = pd.Series([overall_avg] * 7, index=range(7))
        
        holiday_analysis = []
        
        for date_str, event_info in all_events.items():
            try:
                date = pd.to_datetime(date_str)
                if date not in df_holiday.index:
                    continue
                
                holiday_value = df_holiday.loc[date, 'value']
                weekday = date.dayofweek
                
                if baseline_method == 'weekday':
                    weekday_baseline = weekday_avg.get(weekday, overall_avg)
                else:
                    weekday_baseline = overall_avg
                
                if pd.isna(weekday_baseline) or weekday_baseline == 0:
                    continue
                
                gain_coefficient = holiday_value / weekday_baseline
                gain_percent = (gain_coefficient - 1) * 100
                
                holiday_analysis.append({
                    'date': date,
                    'name': event_info.get('name', 'Unknown'),
                    'type': event_info.get('type', 'Event'),
                    'value': holiday_value,
                    'baseline': weekday_baseline,
                    'gain_coefficient': gain_coefficient,
                    'gain_percent': gain_percent
                })
            except Exception as e:
                print(f"Warning: Could not analyze {date_str}: {e}")
                continue
        
        if not holiday_analysis:
            print("Error: No valid holiday data to analyze")
            return None
        
        analysis_df = pd.DataFrame(holiday_analysis)
        
        if sort_by == 'gain':
            analysis_df = analysis_df.sort_values('gain_coefficient', ascending=True)
        elif sort_by == 'date':
            analysis_df = analysis_df.sort_values('date', ascending=True)
        elif sort_by == 'value':
            analysis_df = analysis_df.sort_values('value', ascending=True)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        colors = ['#E74C3C' if x > 1 else '#3498DB' for x in analysis_df['gain_coefficient']]
        
        y_pos = np.arange(len(analysis_df))
        bars = ax.barh(y_pos, analysis_df['gain_coefficient'] - 1, 
                        left=1, color=colors, alpha=0.8, edgecolor='white', linewidth=0.5)
        
        ax.axvline(x=1, color='#2C3E50', linestyle='-', linewidth=2, label='Baseline (Normal Day)')
        
        max_gain = analysis_df['gain_coefficient'].max()
        min_gain = analysis_df['gain_coefficient'].min()
        
        for i, bar in enumerate(bars):
            gain = analysis_df.iloc[i]['gain_coefficient']
            gain_pct = analysis_df.iloc[i]['gain_percent']
            
            if gain > 1:
                x_pos = gain + (max_gain - 1) * 0.02
                align = 'left'
                label = f"+{gain_pct:.1f}%\n({int(analysis_df.iloc[i]['value']):,} views)"
            else:
                x_pos = gain - (1 - min_gain) * 0.02 if min_gain < 1 else gain - 0.02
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
            plt.Rectangle((0, 0), 1, 1, facecolor='#E74C3C', alpha=0.8, 
                         label='Positive Effect (Above Baseline)'),
            plt.Rectangle((0, 0), 1, 1, facecolor='#3498DB', alpha=0.8, 
                         label='Negative Effect (Below Baseline)'),
            plt.Line2D([0], [0], color='#2C3E50', linewidth=2, 
                      label='Normal Day Baseline (1.0x)')
        ]
        
        ax.legend(handles=legend_elements, loc='lower right', fontsize=10)
        
        ax.grid(True, alpha=0.3, axis='x')
        
        positive_count = len(analysis_df[analysis_df['gain_coefficient'] > 1])
        negative_count = len(analysis_df[analysis_df['gain_coefficient'] <= 1])
        avg_gain = (analysis_df['gain_coefficient'].mean() - 1) * 100
        max_gain_pct = (analysis_df['gain_coefficient'].max() - 1) * 100
        min_gain_pct = (analysis_df['gain_coefficient'].min() - 1) * 100
        
        stats_text = f"Total Events Analyzed: {len(analysis_df)}\n"
        stats_text += f"Positive Effects: {positive_count}\n"
        stats_text += f"Negative Effects: {negative_count}\n"
        stats_text += f"Average Gain: {avg_gain:.1f}%\n"
        stats_text += f"Max Gain: {max_gain_pct:.1f}%\n"
        stats_text += f"Min Gain: {min_gain_pct:.1f}%"
        
        fig.text(0.02, 0.02, stats_text, fontsize=10,
                bbox=dict(facecolor='white', alpha=0.9, edgecolor='lightgray', pad=5))
        
        method_note = f"Baseline Method: {baseline_method} average"
        if use_dynamic_holidays:
            method_note += f"\nYear Range: {min_year}-{max_year}"
        
        fig.text(0.98, 0.02, method_note, fontsize=9, ha='right',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='lightgray', pad=5))
        
        plt.tight_layout()
        _save_figure(fig, 'holiday_effect_plot.png')
        return fig
        
    except Exception as e:
        print(f"Error in draw_holiday_effect_plot: {e}")
        import traceback
        traceback.print_exc()
        return None

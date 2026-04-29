import time_series_visualizer
import matplotlib
matplotlib.use('Agg')
import warnings
warnings.filterwarnings('ignore')
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print("=" * 60)
print("Generating Time Series Visualizations")
print("=" * 60)

# Original visualizations
print("\n1. Generating Line Plot...")
time_series_visualizer.draw_line_plot()
print("   OK - line_plot.png created")

print("\n2. Generating Bar Plot...")
time_series_visualizer.draw_bar_plot()
print("   OK - bar_plot.png created")

print("\n3. Generating Box Plot...")
time_series_visualizer.draw_box_plot()
print("   OK - box_plot.png created")

# New visualizations
print("\n4. Generating Radial Ripple Plot...")
try:
    time_series_visualizer.draw_radial_ripple_plot()
    print("   OK - radial_ripple_plot.png created")
except Exception as e:
    print(f"   ERROR - {e}")

print("\n5. Generating Calendar Mosaic Plot...")
try:
    time_series_visualizer.draw_calendar_mosaic_plot()
    print("   OK - calendar_mosaic_plot.png created")
except Exception as e:
    print(f"   ERROR - {e}")

print("\n6. Generating Peak-Valley Chord Plot...")
try:
    time_series_visualizer.draw_peak_valley_chord_plot()
    print("   OK - peak_valley_chord_plot.png created")
except Exception as e:
    print(f"   ERROR - {e}")

print("\n7. Generating STL Decomposition Plot...")
try:
    time_series_visualizer.draw_stl_decomposition_plot()
    print("   OK - stl_decomposition_plot.png created")
except Exception as e:
    print(f"   ERROR - {e}")

print("\n8. Generating Holiday Effect Plot...")
try:
    time_series_visualizer.draw_holiday_effect_plot()
    print("   OK - holiday_effect_plot.png created")
except Exception as e:
    print(f"   ERROR - {e}")

print("\n" + "=" * 60)
print("All visualizations completed!")
print("=" * 60)
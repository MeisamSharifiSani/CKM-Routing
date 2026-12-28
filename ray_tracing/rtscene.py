"""Construction of a Sionna RT scene from the building list of the simulator."""
import mitsuba as mi
mi.set_variant('llvm_ad_mono_polarized')
from sionna.rt import PlanarArray, load_scene_from_string  # noqa: E402

def scene_xml(blds, area=1600.0):
    s = ['<scene version="2.1.0">',
         '<bsdf type="itu-radio-material" id="mat-concrete"><string name="type" value="concrete"/><float name="thickness" value="0.3"/></bsdf>',
         '<bsdf type="itu-radio-material" id="mat-ground"><string name="type" value="medium_dry_ground"/><float name="thickness" value="1.0"/></bsdf>',
         f'<shape type="rectangle" id="gnd"><transform name="to_world"><scale x="{area/2+200}" y="{area/2+200}"/><translate x="{area/2}" y="{area/2}" z="0"/></transform><ref id="mat-ground"/></shape>']
    for k, b in enumerate(blds):
        s.append(f'<shape type="cube" id="bld{k}"><transform name="to_world"><scale x="{b["w"]/2}" y="{b["d"]/2}" z="{b["h"]/2}"/><translate x="{b["cx"]}" y="{b["cy"]}" z="{b["h"]/2}"/></transform><ref id="mat-concrete"/></shape>')
    s.append('</scene>')
    return '\n'.join(s)

def build(blds, fc=2.4e9):
    sc = load_scene_from_string(scene_xml(blds))
    sc.frequency = fc
    sc.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern='iso', polarization='V')
    sc.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern='iso', polarization='V')
    return sc

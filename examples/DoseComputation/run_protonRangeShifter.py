'''
Proton Plan with a Range Shifter
================================
author: OpenTPS team

A range shifter is a slab of material placed in the nozzle, in the path of the beam, that
decreases the energy of the protons before they enter the patient. It is needed for targets
close to the surface: to stop there, the protons must enter the patient with less energy than
most proton machines can deliver (about 70 MeV at least, a range of about 4 cm in water). The
machine then delivers a higher energy, and the range shifter brings it down to what the target
needs.

This example places the spots of a two-beam plan automatically on a target close to the
surface, using a range shifter, and shows how the range shifter decreases their energy. It then
simulates a single spot with and without the range shifter, to show what the range shifter
does to the beam.

running time: ~ 1 minute
'''

# %%
# Setting up the environment in Google Colab
# ------------------------------------------
import sys
if "google.colab" in sys.modules:
    from IPython import get_ipython
    get_ipython().system('git clone https://gitlab.com/openmcsquare/opentps.git')
    get_ipython().system('pip install ./opentps')
    get_ipython().system('pip install scipy==1.10.1')
    import opentps

# %%
# Imports
# -------
import numpy as np
from matplotlib import pyplot as plt

from opentps.core.data.images import CTImage, ROIMask
from opentps.core.data.plan import ProtonPlan, PlanProtonBeam, PlanProtonLayer, RangeShifter
from opentps.core.processing.doseCalculation.mcsquare import MCsquareDoseCalculator
from opentps.core.processing.planInitialization.protonPlanInitialization import buildPBSPlan
from opentps.core.utils.physics.rangeEnergy import energyToRange, rangeToEnergy

# sphinx_gallery_thumbnail_number = 2

# %%
# Dose calculator
# ---------------
# The MCsquare dose calculator comes with a default CT calibration (scanner) and beam data
# library (BDL). We create it first because its CT calibration is used below to convert
# water to Hounsfield units when building the phantom, and to place the spots.

doseCalculator = MCsquareDoseCalculator()

# %%
# Range shifter of the beam model
# -------------------------------
# MCsquare only knows the range shifters described in the beam model, and a plan refers to them
# by their ID. The default BDL describes one: a block of PMMA with a water-equivalent thickness
# (WET) of 74.1 mm, which slows the protons down as much as 74.1 mm of water would.

rangeShifter = doseCalculator.beamModel.rangeShifters[0]
print(rangeShifter)

# %%
# Your own range shifter
# ----------------------
# You can also describe your own range shifter by its material (one of MCsquare's materials),
# density and WET, give it an ID, and add it to the beam model so that MCsquare knows it. Below,
# we use the range shifter of the BDL; use ``myRangeShifter`` instead to use this one.

myRangeShifter = RangeShifter(material='Lexan', density=1.217, WET=40.3)
myRangeShifter.ID = 'RS_Lexan'
doseCalculator.beamModel.rangeShifters.append(myRangeShifter)
print('Range shifters of the beam model:', [rs.ID for rs in doseCalculator.beamModel.rangeShifters])

# %%
# Phantom: box of water with a target close to the surface
# --------------------------------------------------------
# The CT is a 100 x 100 x 100 voxel cube (1 mm voxels) filled with water and surrounded by a
# one-voxel layer of air. The target is a sphere of 10 mm radius in a corner of the phantom:
# its centre is 25 mm below the top surface and 25 mm from the left one.

ctSize = 100
ct = CTImage()
ct.name = 'CT'

target = ROIMask()
target.name = 'TV'
target.spacing = ct.spacing
target.color = (255, 0, 0)  # red
radius = 10
x0, y0, z0 = (26, 26, ctSize // 2)
x, y, z = np.mgrid[0:ctSize, 0:ctSize, 0:ctSize]
r = np.sqrt((x - x0) ** 2 + (y - y0) ** 2 + (z - z0) ** 2)
targetArray = r < radius
target.imageArray = targetArray

huAir = -1024.
huWater = doseCalculator.ctCalibration.convertRSP2HU(1.)
ctArray = huAir * np.ones((ctSize, ctSize, ctSize))
ctArray[1:ctSize - 1, 1:ctSize - 1, 1:ctSize - 1] = huWater
ctArray[targetArray] = 50
ct.imageArray = ctArray

# %%
# Automatic spot placement with a range shifter
# ---------------------------------------------
# Both beams reach the target through only a few centimetres of water: the first one
# (gantry angle 0 degrees) through the top surface, the second one (270 degrees) through the
# left one. ``rangeShifters`` gives ``buildPBSPlan`` one range shifter per beam (``None`` for a
# beam that does not need one). ``buildPBSPlan`` takes it into account when choosing the
# energies, so that the protons still stop in the target after losing the WET of the range
# shifter. It also sets the range shifter in (``'IN'``) on every layer of the beam, 300 mm from
# the isocenter.

gantryAngles = [0., 270.]
couchAngles = [0., 0.]

plan = buildPBSPlan(gantryAngles, couchAngles, target, ct, doseCalculator.ctCalibration,
                    spotSpacing=3.0, layerSpacing=3.0, targetMargin=3.0,
                    rangeShifters=[rangeShifter, rangeShifter])

settings = plan.beams[0].layers[0].rangeShifterSettings
print('Range shifter settings of the first layer of beam 0: {}, {} mm from the isocenter, {} mm WET'.format(
    settings.rangeShifterSetting, settings.isocenterToRangeShifterDistance,
    settings.rangeShifterWaterEquivalentThickness))

# %%
# Energies: the range shifter decreases them
# ------------------------------------------
# Each line is an energy layer of the first beam (the second one is the same, by symmetry). The
# machine delivers energies above its minimum (dashed line), and the range shifter decreases
# them (arrows) to the energies the protons need when they enter the patient to stop in the
# target, below that minimum.
#
# The energies after the range shifter are estimated from the range-energy relation in water:
# the range of the protons leaving the machine, minus the WET of the range shifter.

minimumEnergy = 70.  # MeV, typical minimum energy of a proton machine

energiesFromMachine = [layer.nominalEnergy for layer in plan.beams[0].layers]
energiesAfterRS = [rangeToEnergy(energyToRange(energy) - rangeShifter.WET / 10)  # ranges in cm
                   for energy in energiesFromMachine]
print('Leaving the machine: {} layers from {:.1f} to {:.1f} MeV'.format(
    len(energiesFromMachine), min(energiesFromMachine), max(energiesFromMachine)))
print('After the range shifter: from {:.1f} to {:.1f} MeV'.format(min(energiesAfterRS), max(energiesAfterRS)))

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(np.zeros(len(energiesFromMachine)), energiesFromMachine, marker='_', s=800, color='tab:orange')
ax.scatter(np.ones(len(energiesAfterRS)), energiesAfterRS, marker='_', s=800, color='tab:orange')
for before, after in zip(energiesFromMachine, energiesAfterRS):
    ax.annotate('', xy=(0.9, after), xytext=(0.1, before),
                arrowprops=dict(arrowstyle='->', color='gray', alpha=.6))
ax.text(0.5, np.mean(energiesFromMachine), 'decreased by the range shifter\n({} mm WET)'.format(rangeShifter.WET),
        ha='left', va='bottom', color='gray')
ax.axhline(minimumEnergy, color='gray', linestyle='--', label='Typical minimum energy of a machine')
ax.set_xticks([0, 1])
ax.set_xticklabels(['Leaving the machine', 'Entering the patient\n(after the range shifter)'])
ax.set_xlim(-0.5, 1.5)
ax.set_ylabel('Energy of the layers (MeV)')
ax.legend(loc='lower left')
plt.tight_layout()
plt.show()

# %%
# One spot, with and without range shifter
# ----------------------------------------
# To see what the range shifter does to the beam, we simulate a single spot (1 MU) at the
# lowest energy of the first beam, in the same box of water without the target, aimed from the
# top at its centre: once without and once with the range shifter. This also shows how to set a
# range shifter by hand: on the beam, and on each layer (in or out, distance to the isocenter,
# WET).

waterPhantom = ct.copy()
waterPhantom.imageArray = np.where(targetArray, huWater, ctArray)  # water instead of the target

energy = min(energiesFromMachine)
centre = ctSize // 2  # centre of the phantom (voxel index, and mm with 1 mm voxels)


def singleSpotPlan(shifter=None):
    """Plan with one spot of 1 MU at the given energy, from the top, with an optional range shifter."""
    layer = PlanProtonLayer(energy)
    layer.appendSpot(0, 0, 1)
    beam = PlanProtonBeam()
    beam.gantryAngle = 0.
    beam.isocenterPosition = np.array([centre, centre, centre], dtype=float)
    if shifter is not None:
        beam.rangeShifter = shifter
        layer.rangeShifterSettings.rangeShifterSetting = 'IN'
        layer.rangeShifterSettings.isocenterToRangeShifterDistance = 300.  # mm
        layer.rangeShifterSettings.rangeShifterWaterEquivalentThickness = shifter.WET
    beam.appendLayer(layer)
    spotPlan = ProtonPlan()
    spotPlan.appendBeam(beam)
    return spotPlan


doseCalculator.nbPrimaries = 5e6
spotDoses = {
    'Without range shifter': doseCalculator.computeDose(waterPhantom, singleSpotPlan()).imageArray,
    'With range shifter': doseCalculator.computeDose(waterPhantom, singleSpotPlan(rangeShifter)).imageArray,
}

# %%
# The two spots
# -------------
# Top: dose of each spot in the axial slice through its axis (each in % of its maximum). Bottom
# left: the integrated depth dose, the dose summed over each plane perpendicular to the beam,
# along the depth. Bottom right: the lateral profile of each spot at the depth where the spot
# with range shifter stops.
#
# * The range shifter pulls the Bragg peak back by about its WET: from deep in the phantom to
#   about 1 cm below the surface. That is the depth this energy covers in the plan: as the lowest
#   energy of the beam, it is used for the near edge of the target, expanded by its margin.
# * The protons scatter in the range shifter and in the air between it and the patient, so the
#   spot is much wider. This is the price of a range shifter: a wider lateral penumbra, all the
#   more as the range shifter is far from the patient.

y_mm = ct.origin[1] + np.arange(ctSize) * ct.spacing[1]
x_mm = ct.origin[0] + np.arange(ctSize) * ct.spacing[0]
depthDoses = {label: dose.sum(axis=(0, 2)) for label, dose in spotDoses.items()}
peaks = {label: y_mm[np.argmax(depthDose)] for label, depthDose in depthDoses.items()}
peakIndexWithRS = np.argmax(depthDoses['With range shifter'])
colours = {'Without range shifter': 'tab:blue', 'With range shifter': 'tab:orange'}


def fullWidthHalfMaximum(profile):
    """Width (in voxels) of the part of the profile above half its maximum."""
    above = np.flatnonzero(profile >= profile.max() / 2)
    return above[-1] - above[0] + 1


fig, ax = plt.subplots(2, 2, figsize=(12, 10))
for axis, (label, dose) in zip(ax[0], spotDoses.items()):
    doseSlice = 100 * dose[:, :, centre] / dose[:, :, centre].max()
    axis.imshow(waterPhantom.imageArray[:, :, centre].T, cmap='gray')
    image = axis.imshow(np.ma.masked_where(doseSlice < 1, doseSlice).T, cmap='jet', alpha=.6, vmin=0, vmax=100)
    cbar = plt.colorbar(image, ax=axis)
    cbar.set_label('Dose (% of the maximum)')
    axis.set_title('{:.0f} MeV spot {}\n(Bragg peak at y = {:.0f} mm)'.format(energy, label.lower(), peaks[label]))
    axis.axis('off')

for label, depthDose in depthDoses.items():
    ax[1, 0].plot(y_mm, 100 * depthDose / depthDose.max(), color=colours[label], label=label)
ax[1, 0].annotate('', xy=(peaks['With range shifter'], 105), xytext=(peaks['Without range shifter'], 105),
                  arrowprops=dict(arrowstyle='->', color='gray'))
ax[1, 0].text(np.mean(list(peaks.values())), 107, 'shifted by {:.0f} mm'.format(
    peaks['Without range shifter'] - peaks['With range shifter']), ha='center', color='gray')
ax[1, 0].set_ylim(0, 115)
ax[1, 0].set_xlabel('y (mm): depth below the top surface')
ax[1, 0].set_ylabel('Integrated depth dose (% of the maximum)')
ax[1, 0].set_title('Depth dose')
ax[1, 0].legend(loc='center left')

for label, dose in spotDoses.items():
    profile = dose[:, peakIndexWithRS, centre]
    width = fullWidthHalfMaximum(profile) * ct.spacing[0]
    ax[1, 1].plot(x_mm, 100 * profile / profile.max(), color=colours[label],
                  label='{} (FWHM {:.0f} mm)'.format(label, width))
ax[1, 1].set_xlabel('x (mm)')
ax[1, 1].set_ylabel('Dose (% of the maximum)')
ax[1, 1].set_title('Lateral profile at y = {:.0f} mm'.format(y_mm[peakIndexWithRS]))
ax[1, 1].legend(loc='upper left')
plt.tight_layout()
plt.show()

'''
Proton Plan with Manual Spot Placement
======================================
author: OpenTPS team

This example shows how to build a proton plan from scratch (beams, energy layers and spots),
save it and load it back, then compute its dose on a simple water phantom with the MCsquare
Monte Carlo dose engine.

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
import os
import logging

import numpy as np
from matplotlib import pyplot as plt

from opentps.core.data.images import CTImage, ROIMask
from opentps.core.data.plan import ProtonPlan, PlanProtonBeam, PlanProtonLayer
from opentps.core.io.serializedObject.serializedObjectIO import loadRTPlan, saveRTPlan
from opentps.core.processing.doseCalculation.mcsquare import MCsquareDoseCalculator
from opentps.core.processing.imageProcessing.resampler3D import resampleImage3DOnImage3D

logger = logging.getLogger(__name__)

# %%
# Output path
# -----------
# The plan created below is saved in an ``output`` folder in the current working directory.

output_path = os.path.join(os.getcwd(), 'output')
os.makedirs(output_path, exist_ok=True)
logger.info('Files will be stored in {}'.format(output_path))

# %%
# Dose calculator
# ---------------
# The MCsquare dose calculator comes with a default CT calibration (scanner) and beam data
# library (BDL). We create it first because its CT calibration is used below to convert
# water to Hounsfield units when building the phantom.

doseCalculator = MCsquareDoseCalculator()

# %%
# Phantom: box of water with a spherical target
# ---------------------------------------------
# The CT is a 100 x 100 x 100 voxel cube (1 mm voxels) filled with water and surrounded by a
# one-voxel layer of air. The target is a sphere of 10 mm radius at the centre of the phantom,
# given a slightly higher HU value so that it is visible on the CT.

ctSize = 100
ct = CTImage()
ct.name = 'CT'

target = ROIMask()
target.name = 'TV'
target.spacing = ct.spacing
target.color = (255, 0, 0)  # red
radius = 10
x0, y0, z0 = (ctSize // 2, ctSize // 2, ctSize // 2)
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
# Create a plan from scratch and save it
# --------------------------------------
# The plan has two beams, both aimed at the centre of the target (isocenter), at gantry angles
# 0 and 120 degrees. Each beam holds one or more energy layers (nominal energy in MeV), and each
# layer holds spots defined by their (x, y) position in mm in the beam's eye view and their
# weight in MU.
#
# This is a toy plan meant to show how a plan is structured: the spots are placed by hand and
# do not cover the target. See the plan optimization examples to build a plan that does.

plan = ProtonPlan()
plan.appendBeam(PlanProtonBeam())
plan.appendBeam(PlanProtonBeam())
plan.beams[0].isocenterPosition = target.centerOfMass
plan.beams[1].isocenterPosition = target.centerOfMass
plan.beams[1].gantryAngle = 120.
plan.beams[0].appendLayer(PlanProtonLayer(100)) # create a layer with the given nominal energy (MeV) in the first beam
plan.beams[0].appendLayer(PlanProtonLayer(90))
plan.beams[1].appendLayer(PlanProtonLayer(80))

plan.beams[0].layers[0].appendSpot([-25, 0, 25], [0, 0, 0], [0.2, 0.3, 0.2])
plan.beams[0].layers[1].appendSpot([0, 0], [-25, 25], [0.2, 0.2])
plan.beams[1].layers[0].appendSpot(0, 0, 0.4)

saveRTPlan(plan, os.path.join(output_path, 'dummy_plan.tps'))

# %%
# Load the plan back
# ------------------
# Plans are saved in the OpenTPS serialized format (``.tps``) and can be loaded back with
# ``loadRTPlan``.

plan2 = loadRTPlan(os.path.join(output_path, 'dummy_plan.tps'))

for i, beam in enumerate(plan2.beams):
    print('Beam {}: gantry angle {} deg'.format(i, beam.gantryAngle))
    for layer in beam.layers:
        print('  {} MeV: {} spot(s), MU = {}'.format(layer.nominalEnergy, layer.numberOfSpots, layer.spotMUs))

# %%
# Dose computation
# ----------------
# MCsquare simulates ``nbPrimaries`` protons: more primaries give less statistical noise but
# take longer to run.

doseCalculator.nbPrimaries = 1e7
doseImage = doseCalculator.computeDose(ct, plan)

# %%
# Extract slices through the target
# ---------------------------------
# The dose is resampled on the CT grid, then we take the three orthogonal slices passing
# through the target's centre of mass.

doseOnCT = resampleImage3DOnImage3D(doseImage, ct)
X_coord, Y_coord, Z_coord = target.getVoxelIndexFromPosition(target.centerOfMass)

slices = {
    'Sagittal (x = {})'.format(X_coord): (ct.imageArray[X_coord, :, :],
                                          target.imageArray[X_coord, :, :],
                                          doseOnCT.imageArray[X_coord, :, :]),
    'Coronal (y = {})'.format(Y_coord): (ct.imageArray[:, Y_coord, :],
                                         target.imageArray[:, Y_coord, :],
                                         doseOnCT.imageArray[:, Y_coord, :]),
    'Axial (z = {})'.format(Z_coord): (ct.imageArray[:, :, Z_coord],
                                       target.imageArray[:, :, Z_coord],
                                       doseOnCT.imageArray[:, :, Z_coord]),
}

# %%
# Display dose
# ------------
# The target contour is drawn in red on top of the CT and the dose.

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for axis, (title, (img_ct, img_mask, img_dose)) in zip(ax, slices.items()):
    axis.imshow(img_ct.T, cmap='gray')
    axis.contour(img_mask.T, levels=[0.5], colors='red')  # target
    dose = axis.imshow(img_dose.T, cmap='jet', alpha=.5)
    cbar = plt.colorbar(dose, ax=axis)
    cbar.set_label('Dose (Gy)')
    axis.set_title(title)
    axis.axis('off')
plt.tight_layout()
plt.show()

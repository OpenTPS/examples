'''
Proton Plan with Automatic Spot Placement
=========================================
author: OpenTPS team

This example shows how to let OpenTPS place the spots of a proton plan automatically so that
they cover the target, then compute the dose of this plan on a simple water phantom with the
MCsquare Monte Carlo dose engine. No optimization is performed: every spot keeps the same weight.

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
from opentps.core.io.serializedObject.serializedObjectIO import saveRTPlan
from opentps.core.processing.doseCalculation.mcsquare import MCsquareDoseCalculator
from opentps.core.processing.imageProcessing.resampler3D import resampleImage3DOnImage3D
from opentps.core.processing.planInitialization.protonPlanInitialization import buildPBSPlan

logger = logging.getLogger(__name__)

# sphinx_gallery_thumbnail_number = 2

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
# water to Hounsfield units when building the phantom, and to place the spots.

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
# Automatic spot placement
# ------------------------
# ``buildPBSPlan`` creates one beam per gantry angle, all aimed at the centre of mass of the
# target (isocenter), and places the spots:
#
# * in the beam's eye view, spots are laid on a hexagonal grid ``spotSpacing`` mm apart, and only
#   those whose path crosses the target expanded by ``targetMargin`` mm are kept;
# * along each spot's path, energy layers are added every ``layerSpacing`` mm of water-equivalent
#   depth to cover the expanded target, plus one extra layer on its proximal and distal sides.
#
# Every spot is given a weight of 1 MU. The weights are not optimized.

gantryAngles = [0., 120.]
couchAngles = [0., 0.]

plan = buildPBSPlan(gantryAngles, couchAngles, target, ct, doseCalculator.ctCalibration,
                    spotSpacing=2.0, layerSpacing=2.0, targetMargin=3.0)

for i, beam in enumerate(plan.beams):
    energies = [layer.nominalEnergy for layer in beam.layers]
    print('Beam {}: gantry angle {} deg, {} layers from {:.1f} to {:.1f} MeV, {} spots'.format(
        i, beam.gantryAngle, len(beam.layers), min(energies), max(energies), beam.numberOfSpots))
print('Total number of spots: {}'.format(plan.numberOfSpots))

saveRTPlan(plan, os.path.join(output_path, 'spotPlacement_plan.tps'))

# %%
# Spot map
# --------
# Each dot is a spot position in the beam's eye view, coloured by the number of energy layers
# that have a spot there. The positions follow the outline of the expanded target, and more
# layers are needed in its centre, where the target is thickest along the beam.

fig, ax = plt.subplots(1, len(plan.beams), figsize=(6 * len(plan.beams), 5))
for axis, beam in zip(ax, plan.beams):
    xy, nbLayers = np.unique(beam.spotXY, axis=0, return_counts=True)
    spots = axis.scatter(xy[:, 0], xy[:, 1], c=nbLayers, cmap='viridis', s=20)
    cbar = plt.colorbar(spots, ax=axis)
    cbar.set_label('Number of energy layers')
    axis.set_title('Beam at gantry angle {} deg'.format(beam.gantryAngle))
    axis.set_xlabel('x (mm)')
    axis.set_ylabel('y (mm)')
    axis.set_aspect('equal')
plt.tight_layout()
plt.show()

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
# The target contour is drawn in red on top of the CT and the dose. The spots now cover the
# whole target, but since they all have the same weight the dose inside it is not uniform.
# The plan optimization examples show how to optimize the spot weights to get a uniform dose.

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

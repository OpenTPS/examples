'''
Photon Plan with Automatic Beamlet Placement
============================================
author: OpenTPS team

This example shows how to create a photon plan whose beamlets are placed automatically to cover
the target, then compute its dose on a simple water phantom with the Collapsed Cone Convolution
(CCC) dose engine. No optimization is performed: every beamlet keeps the same weight.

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
from opentps.core.processing.doseCalculation.ccc import CCCDoseCalculator
from opentps.core.processing.imageProcessing.resampler3D import resampleImage3DOnImage3D
from opentps.core.processing.planInitialization.photonPlanInitialization import buildIMRTPlan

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
# The CCC dose calculator comes with a default CT calibration, used to convert Hounsfield units
# to mass densities. It computes the dose of each beamlet separately and splits them into
# ``batchSize`` batches that run in parallel.

doseCalculator = CCCDoseCalculator(batchSize=4)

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
huWater = doseCalculator.ctCalibration.convertMassDensity2HU(1.)
ctArray = huAir * np.ones((ctSize, ctSize, ctSize))
ctArray[1:ctSize - 1, 1:ctSize - 1, 1:ctSize - 1] = huWater
ctArray[targetArray] = 50
ct.imageArray = ctArray

# %%
# Automatic beamlet placement
# ---------------------------
# ``buildIMRTPlan`` creates one static beam per gantry angle, all aimed at the centre of mass of
# the target (isocenter). For each beam, the target expanded by ``targetMargin`` mm is projected
# in the beam's eye view and covered with beamlets on a grid of ``xBeamletSpacing_mm`` by
# ``yBeamletSpacing_mm``.
#
# Every beamlet is given a weight of 1 MU. The weights are not optimized, so each beam is simply
# an open field covering the target.

gantryAngles = [0., 120.]
couchAngles = [0., 0.]

plan = buildIMRTPlan(gantryAngles, couchAngles, target, ct, doseCalculator.ctCalibration,
                     xBeamletSpacing_mm=5.0, yBeamletSpacing_mm=5.0, targetMargin=5.0)

for i, beam in enumerate(plan.beams):
    print('Beam {}: gantry angle {} deg, {} beamlets'.format(i, beam.gantryAngle_degree, beam.numberOfBeamlets))
print('Total number of beamlets: {}'.format(plan.numberOfBeamlets))

saveRTPlan(plan, os.path.join(output_path, 'photon_plan.tps'))

# %%
# Beamlet map
# -----------
# Each square is a beamlet in the beam's eye view (at the isocenter plane). Together they form
# the field of each beam, which covers the projection of the expanded target on the beamlet grid.

fig, ax = plt.subplots(1, len(plan.beams), figsize=(6 * len(plan.beams), 5))
for axis, beam in zip(ax, plan.beams):
    xy = np.asarray(beam.beamletsXY_mm)
    axis.scatter(xy[:, 0], xy[:, 1], marker='s', s=60)
    axis.set_title('Beam at gantry angle {} deg'.format(beam.gantryAngle_degree))
    axis.set_xlabel('x (mm)')
    axis.set_ylabel('y (mm)')
    axis.set_aspect('equal')
plt.tight_layout()
plt.show()

# %%
# Dose computation
# ----------------
# ``computeDose`` converts the CT it is given from Hounsfield units to mass densities in place,
# so we give it a copy to keep ``ct`` unchanged (and the cell safe to run again).

doseImage = doseCalculator.computeDose(ct.copy(), plan)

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
# The target contour is drawn in red on top of the CT and the dose. Unlike protons, photons
# deposit dose all along their path through the phantom: the target gets the highest dose
# where the two beams cross. The plan optimization examples show how to optimize the beamlet
# weights to shape the dose further.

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

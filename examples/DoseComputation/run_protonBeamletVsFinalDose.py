'''
Proton Beamlet Dose vs Final Dose
=================================
author: OpenTPS team

MCsquare can compute the dose of a proton plan in two ways:

* **final dose**: the whole plan is simulated in one run, with the protons shared between the
  spots according to their weights (MU). The result is the dose image of the plan.
* **beamlet dose**: each spot is simulated on its own, with a weight of 1 MU. The result is one
  dose distribution per spot (a *beamlet*), stored as a column of a sparse matrix called the
  *dose influence matrix*. The dose of the plan for any spot weights is then the product of this
  matrix with the vector of weights.

This example computes both for the same plan, without optimization, and compares them. It also
shows how the beamlets can be kept only inside the regions of interest (ROIs) that an optimizer
would look at, to save memory.

running time: ~ 2 minutes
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
import time

import numpy as np
from matplotlib import pyplot as plt

from opentps.core.data.images import CTImage, ROIMask
from opentps.core.processing.doseCalculation.mcsquare import MCsquareDoseCalculator
from opentps.core.processing.imageProcessing import roiMasksProcessing
from opentps.core.processing.imageProcessing.resampler3D import resampleImage3DOnImage3D
from opentps.core.processing.planInitialization.protonPlanInitialization import buildPBSPlan

# sphinx_gallery_thumbnail_number = 2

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

X_coord, Y_coord, Z_coord = target.getVoxelIndexFromPosition(target.centerOfMass)

# %%
# Regions of interest
# -------------------
# An optimizer only evaluates its objectives inside a few ROIs, typically the target and the
# organs at risk. Here we use the target and a ring of healthy tissue, 10 mm thick, around it.

ring = roiMasksProcessing.dilateMask(target, radius=10, inPlace=False)
ring.imageArray = np.logical_and(ring.imageArray, np.logical_not(target.imageArray))
ring.name = 'Ring'
ring.color = (0, 0, 255)  # blue

roiFraction = np.logical_or(target.imageArray, ring.imageArray).mean()
print('The target and the ring cover {:.1f} % of the CT voxels'.format(100 * roiFraction))

# %%
# Automatic spot placement
# ------------------------
# As in the automatic spot placement example, ``buildPBSPlan`` places the spots of two beams
# (0 and 120 degrees) to cover the target, with 1 MU per spot. In beamlet mode every spot is
# simulated separately, so the computation time grows with the number of spots: we keep a
# coarse 2 mm grid here.

plan = buildPBSPlan([0., 120.], [0., 0.], target, ct, doseCalculator.ctCalibration,
                    spotSpacing=2.0, layerSpacing=2.0, targetMargin=3.0)
print('Number of spots: {}'.format(plan.numberOfSpots))

# %%
# Beamlet dose
# ------------
# ``computeBeamlets`` simulates each spot separately with a weight of 1 MU, whatever its weight
# in the plan. Here ``nbPrimaries`` is the number of protons simulated **per spot**.
#
# With ``roi=[target, ring]``, only the voxels inside these ROIs are kept: the dose deposited
# elsewhere is simulated, but dropped when the beamlets are read, since an optimizer would never
# look at it.

doseCalculator.nbPrimaries = 5e4
start = time.perf_counter()
beamlets = doseCalculator.computeBeamlets(ct, plan, roi=[target, ring])
timeBeamlets = time.perf_counter() - start

# %%
# Final dose
# ----------
# ``computeDose`` simulates the whole plan in one run. ``nbPrimaries`` is the total number of
# protons simulated for the plan, which MCsquare shares between the spots according to their MU.
# The dose is scored in every voxel of the CT.

doseCalculator.nbPrimaries = 1e8
start = time.perf_counter()
finalDose = doseCalculator.computeDose(ct, plan)
timeFinal = time.perf_counter() - start

# %%
# The dose influence matrix
# -------------------------
# The beamlets form a sparse matrix with one row per voxel of the scoring grid and one column
# per spot. Each column is the dose (in Gy) of one spot delivering 1 MU. Only the non-zero values
# are stored, so keeping the beamlets inside the ROIs only directly reduces the memory they take.

beamletMatrix = beamlets.toSparseMatrix()
memoryMB = (beamletMatrix.data.nbytes + beamletMatrix.indices.nbytes + beamletMatrix.indptr.nbytes) / 1e6
print('Matrix size: {} voxels x {} spots'.format(*beamletMatrix.shape))
print('Non-zero values: {} ({:.2f} % of the matrix), {:.1f} MB in memory'.format(
    beamletMatrix.nnz, 100 * beamletMatrix.nnz / np.prod(beamletMatrix.shape), memoryMB))

# %%
# Dose of a set of spot weights
# -----------------------------
# The dose for given spot weights ``w`` (one value per spot, in MU) is the matrix-vector product
# ``beamletMatrix @ w``. ``toDoseImage`` computes this product for the weights stored in the
# beamlets, and turns the result into a dose image on the scoring grid.


def doseFromBeamlets(beamlets, weights):
    beamlets._weights = np.asarray(weights, dtype=np.float32)
    return beamlets.toDoseImage()


def showDose(axis, dose, title, vmax=None, doseLabel='Dose (Gy)'):
    """Axial slice through the target: CT, dose (left transparent where it is zero) and ROIs."""
    doseSlice = resampleImage3DOnImage3D(dose, ct).imageArray[:, :, Z_coord]
    axis.imshow(ct.imageArray[:, :, Z_coord].T, cmap='gray')
    image = axis.imshow(np.ma.masked_where(doseSlice <= 0, doseSlice).T, cmap='jet', alpha=.6,
                        vmin=0, vmax=vmax)
    axis.contour(target.imageArray[:, :, Z_coord].T, levels=[0.5], colors='red')
    axis.contour(ring.imageArray[:, :, Z_coord].T, levels=[0.5], colors='blue')
    cbar = plt.colorbar(image, ax=axis)
    cbar.set_label(doseLabel)
    axis.set_title(title)
    axis.axis('off')


def showBeamDirection(axis, gantryAngle):
    """Arrow pointing in the direction the beam travels, in the axial slice (1 mm voxels)."""
    direction = np.array([-np.sin(np.radians(gantryAngle)), np.cos(np.radians(gantryAngle))])
    isocenter = np.array([X_coord, Y_coord])
    axis.annotate('beam', xy=isocenter - 25 * direction, xytext=isocenter - 45 * direction,
                  ha='center', va='center', fontsize=9,
                  arrowprops=dict(arrowstyle='->', color='black', lw=1.5))


# %%
# A few beamlets
# --------------
# A weight vector with a single 1 gives the dose of that spot alone, for 1 MU: one column of the
# dose influence matrix. Each panel below shows a different beamlet, numbered by its column in
# the matrix, which is also the index of its spot in the plan. They are the spots closest to the
# isocenter in:
#
# * the highest energy layer of the first beam: its Bragg peak lies beyond the target, in the ring;
# * a middle energy layer of the first beam, which stops earlier, in the target;
# * a middle energy layer of the second beam, coming from another direction.
#
# The arrow shows where each beam comes from. The dose of each beamlet stops at the outer edge
# of the ring (blue): outside the ROIs, including along the path of the beam before it reaches
# them, the dose was not kept.


def centralSpot(beamIndex, layerIndex):
    """Index, among all the spots of the plan, of the spot closest to the isocenter in a layer."""
    beam = plan.beams[beamIndex]
    first = sum(b.numberOfSpots for b in plan.beams[:beamIndex]) \
        + sum(layer.numberOfSpots for layer in beam.layers[:layerIndex])
    return first + np.argmin(np.linalg.norm(beam.layers[layerIndex].spotXY, axis=1))


selected = [(0, 0), (0, len(plan.beams[0].layers) // 2), (1, len(plan.beams[1].layers) // 2)]

fig, ax = plt.subplots(1, 3, figsize=(15, 5.5))
for axis, (beamIndex, layerIndex) in zip(ax, selected):
    beam = plan.beams[beamIndex]
    spot = centralSpot(beamIndex, layerIndex)
    weights = np.zeros(plan.numberOfSpots)
    weights[spot] = 1.
    title = 'Beamlet #{} (of {})\nBeam {} (gantry {:.0f} deg), layer {}/{}: {:.1f} MeV'.format(
        spot, plan.numberOfSpots, beamIndex, beam.gantryAngle, layerIndex + 1, len(beam.layers),
        beam.layers[layerIndex].nominalEnergy)
    showDose(axis, doseFromBeamlets(beamlets, weights), title, doseLabel='Dose for 1 MU (Gy)')
    showBeamDirection(axis, beam.gantryAngle)
fig.suptitle('Single beamlets: one column of the dose influence matrix, kept in the target (red) '
             'and the ring (blue) only')
plt.tight_layout()
plt.show()

# %%
# Dose of the plan from the beamlets
# ----------------------------------
# With the weights of the plan (1 MU for every spot), the beamlets give back the dose of the
# plan, but only inside the ROIs. There, it matches the final dose up to the statistical noise
# of the two Monte Carlo simulations. Outside them it is zero. The profile on the right, along
# the first beam, shows the entrance dose of the final dose, which the beamlets did not keep.

start = time.perf_counter()
beamletDose = doseFromBeamlets(beamlets, plan.spotMUs)
timeProduct = time.perf_counter() - start

finalProfile = resampleImage3DOnImage3D(finalDose, ct).imageArray[X_coord, :, Z_coord]
beamletProfile = resampleImage3DOnImage3D(beamletDose, ct).imageArray[X_coord, :, Z_coord]
inROIs = np.logical_or(target.imageArray, ring.imageArray)[X_coord, :, Z_coord]
y_mm = ct.origin[1] + np.arange(ctSize) * ct.spacing[1]

vmax = finalDose.imageArray.max()  # same colour scale for both doses

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
showDose(ax[0], finalDose, 'Final dose', vmax=vmax)
showDose(ax[1], beamletDose, 'Dose from the beamlets', vmax=vmax)
ax[2].fill_between(y_mm, 0, 1, where=inROIs, transform=ax[2].get_xaxis_transform(),
                   color='gray', alpha=.2, label='Target + ring')
ax[2].plot(y_mm, finalProfile, label='Final dose')
ax[2].plot(y_mm, beamletProfile, '--', label='Dose from the beamlets')
ax[2].set_xlabel('y (mm)')
ax[2].set_ylabel('Dose (Gy)')
ax[2].set_title('Profile through the target centre')
ax[2].legend()
plt.tight_layout()
plt.show()

# %%
# Final dose or beamlets?
# -----------------------
# Computing the beamlets takes longer than computing the final dose once, and the matrix has to
# be kept in memory. But once it is there, the dose of any set of spot weights is a matrix-vector
# product that takes a fraction of a second.

print('Final dose (one Monte Carlo run):   {:.1f} s'.format(timeFinal))
print('Beamlets (one simulation per spot): {:.1f} s'.format(timeBeamlets))
print('Dose from the beamlets:             {:.1f} ms'.format(1000 * timeProduct))

# %%
# This is why plan optimization works with beamlets: it evaluates the dose of many sets of spot
# weights, and only inside the ROIs of its objectives, so the beamlets are kept only there (often
# on a coarser scoring grid too, to save more memory). Once the weights are optimized, the final
# dose is computed with ``computeDose``: one simulation of the plan with its MUs, which gives the
# dose everywhere in the patient.

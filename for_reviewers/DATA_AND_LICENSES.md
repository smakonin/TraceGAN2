# Data and licenses

## Software and replay inputs

The run source is the archived HLST scheduler and a standalone denoising autoencoder (DAE) from the evaluated revision. Its GNU Affero General Public License text and the NILMTK-contrib Apache 2.0 notice accompany the source. The package includes the saved synthetic waveform bank, the two experiment profiles, the frozen run settings, and verification receipts. [Runtime source inventory](source/source-pins.json) · [Runtime license](source/LICENSE.txt)

Obtain the original recordings and weather inputs from the publishers. The [Figure 3](fig3/README.md), [Table I](table-i/README.md), and [Table V](table-v/README.md) instructions give the required file names and archive paths. Reconstruct the measured-window comparator for Table I from the processed R1Hz recording and the frozen donor starts. [R1Hz data descriptor](https://doi.org/10.1109/IEEEDATA.2026.3746420)

## Dataset attribution

The SmartNIALMeter inputs come from *The SmartNIALMeter Electrical Appliance Disaggregation Dataset*, v1, by Manuel Vogel and contributors, under CC BY 4.0. This package includes derived coverage masks, hourly energy estimates, and score summaries. Hourly estimates use observed 5-s mains readings. Obtain the native HDF5 files separately. [Dataset article](https://doi.org/10.1016/j.dib.2024.110854) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The Figure 3 weather input comes from HUE and uses Environment and Climate Change Canada historical observations for Vancouver International Airport. Follow the publisher’s terms for the original inputs. [HUE article](https://doi.org/10.1016/j.dib.2019.103744) · [ECCC historical climate data](https://climate.weather.gc.ca/)

Figure 3 uses AMPds2 to reconstruct the measured panel. Table V uses ENERTALK training and validation recordings. The linked result instructions identify their original inputs. [AMPds2 article](https://doi.org/10.1038/sdata.2016.37) · [ENERTALK article](https://doi.org/10.1038/s41597-019-0212-5)

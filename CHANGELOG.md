# Changelog

## 0.2.0

**Automatic detection**
* Detection is about 4 times faster: on the test arches the total time went from 424 s to 95 s, with every scanbody correct.
* More scanbodies found in the synthetic test with 30 scanbodies (from 73% to 83%) and more exact or identical models (from 57% to 70%).
* Tilted scanbodies are located by the center of their top instead of the highest point on the rim.
* When a scanbody fits much worse than the others in the same arch, the search covers the whole library.

**Heat map**
* The top of wide scanbodies no longer shows red by mistake: the compared area now covers the whole part.
* Areas the scanner cannot reach (gaps between parts, holes in the scan) show in gray, like the part below the gum, instead of red.

**Libraries**
* Libraries that were not recognized now work, reading the occlusal axis in any direction.
* Libraries from unknown manufacturers are recognized even when the files come lying down, upside down, in centimeters or in inches. When the platform has to be estimated, the scanbody shows a "check the height" warning.
* exocad libraries whose scanbody file sits in a subfolder are read.
* Installing from ZIP or RAR accepts messy packages, including archives inside archives.
* Manufacturer logos in the library list.

**Interface**
* The window fits the monitor on its own. On small screens everything scales down evenly instead of getting squeezed; if the screen changes while the program is open, it offers to reopen already adjusted.
* The scanbody list grows to show all of them and never cuts a row in half.
* Saving the arch runs in the background, with the waiting screen centered.
* Installing libraries no longer makes the window flicker, and the program opens faster.

## 0.1.0

* First release: scanbody swap.

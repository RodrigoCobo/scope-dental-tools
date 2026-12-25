# Changelog

## Occlusal adjustment 0.5.0

* New virtual articulator. Open the bite in millimeters, slide the lower jaw forward, to each side or back with the teeth in contact, and export the arches in that position.
* A transparent articulator is drawn around the arches, with the incisal pin and its table. It can be hidden.
* While the jaw moves, only the points that really touch are colored, and the smallest gap at the front and at the back is shown.
* Midline tool: turn the scan inside the articulator, or go back to the midline Scope found.
* Average values from published studies, all adjustable. A bite scanned in protrusion or in a lateral position sets the condyle angles of the patient.
* With a half arch the articulator is not offered, because it needs both sides.
* The patient name is read from the file names and can be corrected.
* Fixes a freeze that could happen when a calculation finished while the 3D view was being drawn.
* Texts reviewed in the 12 languages.

## Scanbody swap 0.4.0

* New simpler screen, in the same style as the occlusal adjustment: the scanbodies found, the model that goes in, and one button to swap them all.
* Finds the scanbodies up to three times faster, and finds more of them: short ones, tilted ones and ones next to teeth.
* When models look the same above the gum but have different lengths, Scope asks which one was used, because the implant depth depends on it.
* Adding a scanbody with a click only accepts one at that spot, and a weak fit is always marked to check.
* Warns when the new model is for another implant connection.
* The saved file is checked before it replaces an older one. Scan colors are kept, and the original scan is never overwritten.

## 0.4.1

* The home screen shows the size of each tool separately from the shared libraries, which are downloaded only once. Before, every tool showed the same total.
* Closing Scope during a calculation waits for it to stop, avoiding an error on exit.

## Occlusal adjustment 0.4.0

* Drop the two arches and the occlusion is found automatically, from any starting position. The position in the files no longer matters.
* Works with full arches, partial arches and one of each. Scanbodies on the arch are ignored in the calculation.
* Tells you when the result is reliable and when to check it, and offers the other possible positions to compare.
* Fine adjustment of the occlusion height, with the contacts measured again as you change it.
* Manual correction: paint the areas that should touch and fit again.
* New simpler screen, with separate views of the upper and lower arches to see the contacts.

## Bar-I 1.0.1

* Opens CAD files with small mesh defects, closing them automatically instead of showing an error.

## 0.4.0

**New module: Bar-I**
* Creates bars for fixed prostheses, on implants or on teeth, in seven guided steps, and gives you two files: the anatomy and the bar.
* Finds the implants and suggests the margin. You can also draw the margin from scratch and close it with a double click on the first point.
* The bar updates live with height, taper, edge and axis, with a flat or an organic top.
* Sculpting brushes with undo and redo, a controlled cement gap, and grooves or dimples for retention.
* Exports closed STL files, with an optional constructionInfo for the CAM.

**Installing and opening**
* Scope opens normally even if the tools were installed while it was running as administrator. Tools that became locked are repaired or downloaded again.
* Files can be dragged onto the window when Scope runs as administrator.
* The first opening of a tool is faster after a new install, and the loading screen explains a long wait.

**Scanbody swap**
* The library page accepts folders and ZIP, RAR and 7z files dropped anywhere.

**Occlusal adjustment**
* The module is now marked as beta.

**Support**
* A "Buy me a coffee" button on the home screen and on the site, with a Bitcoin QR code for the amount you choose.

## 0.3.1

**Scanbody swap**
* Wide scan bars are found even when the scanner exports flat faces with few points.
* Paint the area: in "Add scanbody", paint over the scanbody and the program searches only there. Clicking on it now also finds wide scan bars.
* Bars with the same shape in several systems get the same system across the whole arch.
* The arch opens fully framed in occlusal view when the search ends.

**Occlusal adjustment**
* Tilted scanbodies are also found and left out of the calculation.
* A warning appears when, without the scanbodies, almost no tooth touches the other arch and the bite has little to rest on.

**Stability**
* Swapping scanbodies, opening the tool and opening the library list no longer freeze the window, even on slower computers.
* Closing Scope during a search exits cleanly, and a file being saved finishes writing first.

## 0.3.0

**Scope is now a hub**
* Scope comes empty and each tool is a module you download from the home screen: get only the ones you want.
* Each module brings the libraries it needs. Libraries shared by several modules are downloaded only once and are removed when no module uses them anymore.
* Modules update from the home screen without reinstalling Scope. Updating Scope or a module keeps your scanbody libraries and the downloaded libraries.
* The installer went from 131 MB to 42 MB. The first module downloads about 160 MB (the 3D libraries); the next ones only a few hundred KB.
* After this update, download Scanbody swap again from the home screen.

**New module: Occlusal adjustment**
* Seats the lower arch in occlusion with the upper, with contact colors, a before and after view and a PDF report in every language.
* Scanbodies are found by their shape and left out of the calculation, so they no longer hold the bite open.

**Interface**
* Greeting on the home screen and a cleaner layout.
* Text and button highlights render correctly on screens with scaling (125%, 150%), and the interface no longer shrinks more than needed on small screens.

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

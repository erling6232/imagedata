import unittest
import os.path
import tempfile
import numpy as np

from imagedata.image_data import calculator, conversion, sort
from imagedata import Series


class TestImageData(unittest.TestCase):

    def test_sort(self):
        with tempfile.TemporaryDirectory() as d:
            sort([os.path.join(d, 'sort'),
                  os.path.join('data', 'dicom')
                  ])

    def test_conversion(self):
        with tempfile.TemporaryDirectory() as d:
            outfile = os.path.join(d, 'dump.nii.gz')
            conversion([
                '--of', 'nifti',
                outfile,
                os.path.join('data', 'dicom', 'time')
            ])
            if not os.path.isfile(outfile):
                raise AssertionError('File does not exist: {}'.format(outfile))

    def test_conversion_2(self):
        with tempfile.TemporaryDirectory() as d:
            outfile = os.path.join(d, '%p')
            conversion([
                '--of', 'nifti',
                '--of', 'dicom',
                outfile,
                os.path.join('data', 'dicom', 'time')
            ])
            dicom_dir = os.path.join(d, 'dicom')
            nifti_file = os.path.join(d, 'nifti.nii.gz')
            if not os.path.isdir(dicom_dir):
                raise AssertionError('File does not exist: {}'.format(dicom_dir))
            if not os.path.isfile(nifti_file):
                raise AssertionError('File does not exist: {}'.format(nifti_file))

    def test_calculator_add(self):
        input_a = os.path.join('data', 'dicom', 'time', 'time00')
        input_b = os.path.join('data', 'dicom', 'time', 'time01')
        a = Series(input_a)
        b = Series(input_b)
        with tempfile.TemporaryDirectory() as d:
            outfile = os.path.join(d, 'result')
            calculator([
                '--of', 'dicom',
                outfile,
                'a+b',
                input_a,
                input_b
            ])
            result = Series(outfile)
            np.testing.assert_equal(a+b, result)

    def test_calculator_one(self):
        input_a = os.path.join('data', 'dicom', 'time', 'time00', 'Image_00019.dcm')
        a = Series(input_a)
        with tempfile.TemporaryDirectory() as d:
            outfile = os.path.join(d, 'result.dcm')
            calculator([
                '--of', 'dicom',
                outfile,
                '1',
                input_a
            ])
            result = Series(outfile)
            np.testing.assert_equal(np.ones_like(a), result)


if __name__ == '__main__':
    unittest.main()

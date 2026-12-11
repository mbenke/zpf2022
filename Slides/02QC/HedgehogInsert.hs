{-# LANGUAGE TemplateHaskell #-}
import           Control.Monad (void)
import           Hedgehog
import qualified Hedgehog.Gen as Gen
import qualified Hedgehog.Range as Range
import qualified Data.List as L

insert :: Int -> [Int] -> [Int]
insert x [] = [x]
insert x (y:ys) 
       | x <= y = x:y:ys
       | otherwise = y:insert x ys

insort [] = []
insort (x:xs) = insert x $ insort xs

ordered :: [Int] -> Bool
ordered [] = True
ordered [x] = True
ordered (x:y:ys) = x <= y && ordered (y:ys)

genInt :: Gen Int
genInt = Gen.int (Range.linear (-100) 100)

genInts :: Gen [Int]
genInts = Gen.list (Range.linear 0 20) genInt

-- Fails: an arbitrary list need not be ordered
prop_insert1 :: Property
prop_insert1 = property $ do
  x  <- forAll genInt
  xs <- forAll genInts
  assert $ ordered (insert x xs)

-- Like QuickCheck's ==>: discard inputs that are not ordered
prop_insert2 :: Property
prop_insert2 = property $ do
  x  <- forAll genInt
  xs <- forAll genInts
  if ordered xs then assert (ordered (insert x xs)) else discard

-- Instead of an Arbitrary instance, a generator of ordered lists
data OrderedInts = OrderedInts [Int] deriving (Eq,Show)

genOrderedInts :: Gen OrderedInts
genOrderedInts = OrderedInts . L.sort <$> genInts

prop_insert4 :: Property
prop_insert4 = property $ do
  x <- forAll genInt
  OrderedInts xs <- forAll genOrderedInts
  assert $ ordered (insert x xs)

main :: IO ()
main = void $ checkSequential $$(discover)
